"""Treino full-batch da PINN com Adam/AdamW e checkpoint retomável."""
from copy import deepcopy
import csv
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import yaml

from data.sampling import sample_points
from equation.cylinder import ScaledModel
from method.classical.mlp import MLP
from optimize.losses import LOSS_NAMES, compute_loss
from evaluation.metrics import evaluate


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


def build_model(problem, cfg):
    m = cfg["model"]
    activations = dict(tanh=nn.Tanh, sigmoid=nn.Sigmoid, silu=nn.SiLU,
                       gelu=nn.GELU, softplus=nn.Softplus, sine=Sine)
    activation = activations[m["activation"]]()
    if m["kind"] == "mlp":
        network = MLP(hidden=m["hidden"], blocks=m["blocks"], activation=activation,
                      input_dim=problem.input_dim, output=3)
    elif m["kind"] == "hybrid":
        from method.hybrid.hnn import HybridPINN
        network = HybridPINN(hidden=m["hidden"], base_blocks=m["blocks"],
                             input_dim=problem.input_dim, output=3, activation=activation,
                             topology=m["topology"], n_qubits=m["n_qubits"], n_layers=m["n_layers"],
                             circuit_type=m["circuit_type"], reuploading=m["reuploading"],
                             freeze_quantum=m["freeze_quantum"])
    elif m["kind"] == "quantum":
        from method.quantum.circuits import QuantumCircuit
        network = nn.Sequential(nn.Linear(problem.input_dim, m["n_qubits"]),
                    QuantumCircuit(m["n_qubits"], m["n_layers"], m["circuit_type"], m["reuploading"]),
                    nn.Linear(m["n_qubits"], 3))
        network[1].requires_grad_(not m["freeze_quantum"])
    else:
        raise ValueError("model.kind deve ser mlp, hybrid ou quantum")
    return ScaledModel(network, problem, m.get("input_normalization", "minmax")).to(device=cfg["runtime"]["device"],
                                            dtype=getattr(torch, cfg["runtime"]["dtype"]))


def training_identity(cfg):
    """Orçamento pode aumentar ao retomar; destino não altera o experimento."""
    result = deepcopy(cfg)
    result.pop("sweep", None)
    # A normalização padrão é idêntica à dos manifestos/checkpoints anteriores.
    if result["model"].get("input_normalization", "minmax") == "minmax":
        result["model"].pop("input_normalization", None)
    result["runtime"].pop("jobs", None)
    result["runtime"].pop("threads_per_job", None)
    result["training"].pop("steps")
    result["runtime"].pop("output_dir")
    return result


def validate_config(cfg):
    t = cfg["training"]
    for seed in (t["seed"], cfg["data"]["seed"], cfg["sampling"].get("seed", 1234)):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seeds devem ser inteiros entre 0 e 2**32-1")
    m = cfg["model"]
    if m["kind"] not in ("mlp", "hybrid", "quantum"):
        raise ValueError("model.kind deve ser mlp, hybrid ou quantum")
    if m.get("input_normalization", "minmax") not in ("minmax", "diameter", "height"):
        raise ValueError("model.input_normalization deve ser minmax, diameter ou height")
    if m["activation"] not in ("tanh", "sigmoid", "silu", "gelu", "softplus", "sine"):
        raise ValueError("Ativação desconhecida")
    for key in ("hidden", "blocks", "n_qubits", "n_layers"):
        if type(m[key]) is not int or m[key] < 1:
            raise ValueError(f"model.{key} deve ser inteiro positivo")
    if m["kind"] == "hybrid" and (m["topology"] not in ("pre", "post", "both") or
            m["blocks"] < (3 if m["topology"] == "both" else 2)):
        raise ValueError("Topologia/profundidade híbrida inválida")
    if m["circuit_type"] not in ("basic", "strong", "hea"):
        raise ValueError("Circuito desconhecido")
    if type(m["reuploading"]) is not bool or type(m["freeze_quantum"]) is not bool:
        raise ValueError("reuploading e freeze_quantum devem ser booleanos")
    for key in ("steps", "log_every", "save_every"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"training.{key} deve ser inteiro positivo")
    for key, value in (("lr_decay_every", t["lr_decay_every"]),
                       ("resample_every", cfg["sampling"]["resample_every"]),
                       ("evaluate_every", t.get("evaluate_every", 500))):
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} deve ser inteiro >= 0")
    for key in ("learning_rate", "lr_decay_factor"):
        if not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f"training.{key} deve ser positivo e finito")
    if t["lr_decay_factor"] < 1:
        raise ValueError("lr_decay_factor deve ser >= 1")
    if t["optimizer"] not in ("adam", "adamw"):
        raise ValueError("optimizer deve ser adam ou adamw")
    weights = t["loss_weights"]
    if set(weights) != set(LOSS_NAMES) or any(not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("loss_weights deve definir todos os termos com pesos finitos >= 0")
    if any(weights[k] <= 0 for k in ("pde_u", "pde_v", "continuity")):
        raise ValueError("A PINN exige pesos positivos para Navier–Stokes e continuidade")
    if cfg["runtime"]["dtype"] not in ("float32", "float64"):
        raise ValueError("dtype deve ser float32 ou float64")
    if cfg["runtime"]["device"] not in ("cpu", "cuda", "mps"):
        raise ValueError("device deve ser cpu, cuda ou mps")
    if cfg["runtime"]["device"] == "mps" and (cfg["model"]["kind"] != "mlp" or cfg["runtime"]["dtype"] != "float32"):
        raise ValueError("Neste runner, MPS suporta apenas MLP float32; circuitos usam CPU/CUDA")


def train(problem, cfg, supervised, folder, resume=False, reference=None):
    validate_config(cfg)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    t = cfg["training"]; seed = t["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build_model(problem, cfg)
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t["optimizer"]](
        [p for p in model.parameters() if p.requires_grad], lr=t["learning_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, t["lr_decay_every"]),
                                               gamma=1/t["lr_decay_factor"] if t["lr_decay_every"] else 1)
    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    data = None if supervised is None else {
        key: torch.as_tensor(supervised[key], device=device, dtype=dtype) for key in ("x", "y")}
    start, elapsed, history = 0, 0., []
    validation_history, evaluation_elapsed, best = [], 0., None
    sampling_seed = cfg["sampling"].get("seed", 1234)
    if resume:
        state = torch.load(folder/"checkpoint.pt", map_location=device, weights_only=False)
        if state["equation"] != vars(problem) or training_identity(state["config"]) != training_identity(cfg):
            raise ValueError("Checkpoint incompatível com as configurações solicitadas")
        start = state["step"]
        if t["steps"] < start:
            raise ValueError("steps é menor que o passo já salvo")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if torch.cuda.is_available() and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([r.cpu() for r in state["cuda_rng"]])
        elapsed, history = state["elapsed_seconds"], state["history"]
        validation_history = state.get("validation_history", [])
        evaluation_elapsed = state.get("evaluation_seconds", 0.)
        best = state.get("best_validation")
    for name, value in (("equation", vars(problem)), ("pinn", cfg)):
        (folder/f"{name}.yaml").write_text(yaml.safe_dump(value, sort_keys=False))
    session_training = 0.
    session_evaluation = 0.
    def training_seconds():
        return elapsed + session_training
    points, previous_group = None, None
    model.train()
    for step in range(start+1, t["steps"]+1):
        step_started = time.perf_counter()
        interval = cfg["sampling"]["resample_every"]
        group = (step-1)//interval if interval else 0
        if points is None or group != previous_group:
            points = sample_points(problem, cfg["sampling"], sampling_seed+group, device, dtype)
            previous_group = group
        optimizer.zero_grad(set_to_none=True)
        loss, terms = compute_loss(model, problem, points, data, t["loss_weights"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss não finita no passo {step}")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError(f"Gradiente não finito no passo {step}")
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step(); scheduler.step()
        row = dict(step=step, lr=lr, total=float(loss.detach()),
                   **{name: float(value.detach()) for name, value in terms.items()})
        # Histórico por passo; loss medida antes da atualização dos parâmetros.
        history.append(row)
        session_training += time.perf_counter()-step_started
        if step == 1 or step % t["log_every"] == 0 or step == t["steps"]:
            print(f"[PINN] {step}/{t['steps']} loss={row['total']:.6g} lr={lr:.3g}", flush=True)
        eval_interval = t.get("evaluate_every", 500)
        if reference is not None and ((eval_interval and step % eval_interval == 0) or step == t["steps"]):
            before = time.perf_counter()
            opt_elapsed = training_seconds()
            metrics, _ = evaluate(model, reference, problem=problem, split="validation")
            score = metrics["selection_score"]
            val_row = dict(step=step, elapsed_seconds=opt_elapsed, selection_score=score,
                           **{f"{key}_{name}":item[key] for name,item in metrics["fields"].items()
                              for key in ("rmse", "relative_l2", "nrmse")})
            validation_history.append(val_row)
            if best is None or score < best["selection_score"]:
                best = dict(step=step, selection_score=score, model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            duration = time.perf_counter()-before
            session_evaluation += duration
        if step % t["save_every"] == 0 or step == t["steps"]:
            state = dict(step=step, equation=vars(problem), config=cfg, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                         elapsed_seconds=training_seconds(), history=history,
                         evaluation_seconds=evaluation_elapsed+session_evaluation,
                         validation_history=validation_history, best_validation=best)
            temporary = folder/"checkpoint.tmp"
            torch.save(state, temporary); temporary.replace(folder/"checkpoint.pt")
            with (folder/"history.tmp").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
            (folder/"history.tmp").replace(folder/"history.csv")
            if validation_history:
                with (folder/"validation_history.tmp").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(validation_history[0])); writer.writeheader(); writer.writerows(validation_history)
                (folder/"validation_history.tmp").replace(folder/"validation_history.csv")
                torch.save(best, folder/"best_validation.tmp")
                (folder/"best_validation.tmp").replace(folder/"best_validation.pt")
    return model, history
