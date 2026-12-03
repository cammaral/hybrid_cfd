#!/usr/bin/env python3
"""Executa uma PINN a partir de configs separadas da equação e da rede."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import product
import multiprocessing
import os
import re
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

import numpy as np
import yaml

from data.reference import load_reference, select_supervision
from data.sampling import sample_points
from equation.cylinder import Cylinder
from evaluation.metrics import evaluate
from optimize.trainer import train, training_identity, validate_config, build_model
from evaluation.physics import evaluate_physics
import time

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_name(cfg):
    m, t = cfg["model"], cfg["training"]
    name = f"{m['kind']}_h{m['hidden']}_b{m['blocks']}_{m['activation']}"
    if m["kind"] != "mlp":
        name += f"_{m['topology'] if m['kind']=='hybrid' else 'q'}_{m['circuit_type']}_q{m['n_qubits']}_l{m['n_layers']}_r{int(m['reuploading'])}"
    return f"{name}_n{cfg['data']['count']}_seed{t['seed']}_lr{t['learning_rate']:g}"


def run(equation_path, pinn_path, *, resume=False, rerun=False, steps=None, device=None, seed=None, overrides=None, label=""):
    if resume and rerun:
        raise ValueError("Escolha resume OU rerun")
    equation = yaml.safe_load(Path(equation_path).read_text())
    cfg = yaml.safe_load(Path(pinn_path).read_text())
    cfg.pop("sweep", None)
    cfg["runtime"].pop("jobs", None)
    cfg["runtime"].pop("threads_per_job", None)
    for key, value in (overrides or {}).items():
        set_parameter(equation, cfg, key, value)
    problem = Cylinder(**equation)
    if seed is not None:
        cfg["training"]["seed"] = seed
    if steps is not None:
        cfg["training"]["steps"] = steps
    if device is not None:
        cfg["runtime"]["device"] = device
    if cfg["data"]["case"] is not None:
        cfg["data"]["case"] = str((ROOT / cfg["data"]["case"]).resolve())
    validate_config(cfg)
    # Detecta amostragem inválida antes de criar qualquer execução.
    sample_points(problem, cfg["sampling"], cfg["sampling"].get("seed", 1234))
    reference = load_reference(problem, cfg["data"])
    supervised = select_supervision(reference, cfg["data"]["count"])
    source = reference["source"] if reference is not None else None
    identity = dict(equation=vars(problem), pinn=training_identity(cfg), reference=source, protocol="stage1-v2")
    name = run_name(cfg) + label
    if len(name.encode()) > 240:
        raise ValueError("Nome muito longo; divida a grade em experimentos menores")
    parent = ROOT / cfg["runtime"]["output_dir"] / f"re{problem.reynolds:g}_{problem.mode}"
    folder = parent / name
    version = 1
    while (folder / "run.json").exists():
        saved = json.loads((folder / "run.json").read_text())
        if saved["identity"] == identity:
            break
        version += 1
        folder = parent / f"{name}__v{version}"
    if rerun:
        folder = folder.with_name(folder.name + datetime.now().strftime("_repeat_%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True, exist_ok=True)
    print(f"[PINN] Resultados: {folder}", flush=True)
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Este experimento já está sendo executado por outro processo") from None
        manifest = folder / "run.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if old["identity"] != identity:
                raise ValueError("Identidade diferente na pasta de resultados")
            if (old["status"] == "completed" and old["steps"] >= cfg["training"]["steps"]
                    and (folder/"checkpoint.pt").is_file() and (folder/"metrics.json").is_file()):
                print("[PINN] Já concluído; treino ignorado. Use --rerun para uma nova execução.")
                return folder
            if not resume:
                raise ValueError("Execução incompleta ou orçamento ampliado. Use --resume para continuar ou --rerun para começar outra")
        elif resume:
            print("[PINN] Sem execução anterior para esta configuração/seed; iniciando uma nova.")
            resume = False
        if resume and (folder/"test_metrics.json").exists():
            raise ValueError("Teste final ja realizado; nao amplie o treino nesta pasta. Use --rerun.")
        if resume and not (folder/"checkpoint.pt").exists():
            raise ValueError("Ainda não há checkpoint; use --rerun para começar outra execução")
        info = dict(identity=identity, status="running", steps=cfg["training"]["steps"], reference=source,
                    supervised_points=0 if supervised is None else len(supervised["x"]),
                    validation_points=0 if reference is None else len(reference["validation_indices"]),
                    test_points=0 if reference is None else len(reference["test_indices"]),
                    updated_at=datetime.now(timezone.utc).isoformat(), physically_validated=False)
        save_json(manifest, info)
        save_json(folder/"reference.json", source)
        if reference is not None:
            np.savez_compressed(folder/"data_indices.npz", supervision=supervised["indices"],
                                train=reference["train_indices"], validation=reference["validation_indices"],
                                test=reference["test_indices"], evaluation=reference["validation_indices"])
        try:
            import torch
            model, history = train(problem, cfg, supervised, folder, resume=resume, reference=reference)
            before = time.perf_counter()
            last_metrics, _ = evaluate(model, reference, problem=problem, split="validation")
            state = torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=False)
            best = state.get("best_validation")
            if best is not None:
                model.load_state_dict(best["model"])
            metrics, predictions = evaluate(model, reference, problem=problem, split="validation")
            metrics["checkpoint"] = "best_validation" if best is not None else "last"
            metrics["step"] = best["step"] if best is not None else state["step"]
            save_json(folder/"metrics.json", metrics)
            save_json(folder/"last_validation_metrics.json", last_metrics)
            if predictions is not None:
                np.savez_compressed(folder/"evaluation.npz", **predictions)
            physics = (evaluate_physics(model, problem) if cfg["training"].get("evaluate_physics", cfg["model"]["kind"] == "mlp")
                       else dict(available=False, reason="Desativado na configuracao"))
            physics["checkpoint"] = metrics["checkpoint"]
            save_json(folder/"physics_metrics.json", physics)
            info.update(status="completed", steps=len(history), selected_step=metrics["step"],
                        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        training_seconds=state["elapsed_seconds"],
                        mean_training_seconds_per_step=state["elapsed_seconds"]/len(history),
                        evaluation_seconds=state.get("evaluation_seconds",0)+time.perf_counter()-before)
            save_json(manifest, info)
        except BaseException as error:
            info.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            save_json(manifest, info)
            raise
    return folder


def final_test(folder, device=None):
    """Avalia somente o checkpoint ja selecionado pela validacao; sem treino."""
    import torch
    folder = Path(folder).resolve()
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = json.loads((folder/"run.json").read_text())
        if info["status"] != "completed" or info["identity"].get("protocol") != "stage1-v2":
            raise ValueError("Teste final exige execucao concluida no protocolo stage1-v2")
        if (folder/"test_metrics.json").exists():
            print("Teste final ja salvo; nao recalculado.")
            return folder
        problem = Cylinder(**yaml.safe_load((folder/"equation.yaml").read_text()))
        cfg = yaml.safe_load((folder/"pinn.yaml").read_text())
        if device is not None:
            cfg["runtime"]["device"] = device
        validate_config(cfg)
        reference = load_reference(problem, cfg["data"])
        if reference is None or reference["source"] != info["reference"]:
            raise ValueError("Referencia ausente ou alterada desde o treinamento")
        with np.load(folder/"data_indices.npz") as indices:
            for split in ("train", "validation", "test"):
                if not np.array_equal(indices[split], reference[split+"_indices"]):
                    raise ValueError("Particao CFD alterada")
        state = torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=False)
        best = state.get("best_validation")
        model = build_model(problem, cfg)
        model.load_state_dict(best["model"] if best is not None else state["model"])
        metrics, predictions = evaluate(model, reference, problem=problem, split="test")
        metrics.update(checkpoint="best_validation" if best is not None else "last",
                       step=best["step"] if best is not None else state["step"])
        np.savez_compressed(folder/"test_evaluation.npz", **predictions)
        save_json(folder/"test_metrics.json", metrics)
        print(f"Teste final salvo: {folder/'test_metrics.json'}")
        return folder


def set_parameter(equation, cfg, key, value):
    parts = key.split(".")
    target = equation if parts[0] == "equation" else cfg
    if parts[0] == "equation":
        parts = parts[1:]
    if not parts:
        raise ValueError("Informe um parâmetro, como equation.reynolds")
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            raise ValueError(f"Parâmetro desconhecido: {key}")
        target = target[part]
    if parts[-1] not in target:
        raise ValueError(f"Parâmetro desconhecido: {key}")
    target[parts[-1]] = value


def expand_grid(equation, cfg, sweeps=(), seeds=None, steps=None, device=None):
    """Listas de parâmetros viram produto cartesiano; data.times é uma lista de tempos."""
    axes = {}
    stack = [("equation", equation), ("", {k:v for k,v in cfg.items() if k != "sweep"})]
    while stack:
        prefix, mapping = stack.pop()
        for name, value in mapping.items():
            key = f"{prefix}.{name}" if prefix else name
            if isinstance(value, dict):
                stack.append((key, value))
            elif isinstance(value, list) and key != "data.times":
                axes[key] = value
    axes.update(cfg.get("sweep", {}))
    for expression in sweeps:
        key, separator, raw = expression.partition("=")
        if not separator:
            raise ValueError("Use --sweep 'model.hidden=[32,64]'")
        axes[key] = yaml.safe_load(raw)
    for key, values in (("training.seed", seeds), ("training.steps", None if steps is None else [steps]),
                        ("runtime.device", None if device is None else [device])):
        if values is not None:
            axes[key] = values
    for key, values in axes.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"A grade de {key} exige uma lista não vazia")
        set_parameter(deepcopy(equation), deepcopy(cfg), key, values[0])
        if key in ("runtime.jobs", "runtime.threads_per_job", "runtime.output_dir"):
            raise ValueError(f"{key} deve ser único para toda a grade")
    variants = []
    for values in product(*axes.values()):
        overrides = dict(zip(axes, values))
        if overrides not in variants:
            variants.append(overrides)
    return variants


def run_job(job):
    import torch
    torch.set_num_threads(job["threads"])
    try:
        folder = run(job["equation"], job["pinn"], overrides=job["parameters"],
                     label=job["label"], resume=job["resume"], rerun=job["rerun"])
        return dict(parameters=job["parameters"], status="completed", folder=str(folder), pid=os.getpid())
    except Exception as error:
        return dict(parameters=job["parameters"], status="failed", error=str(error), pid=os.getpid())


def run_grid(equation_path, pinn_path, *, sweeps=(), seeds=None, steps=None, device=None,
             jobs=None, threads=None, resume=False, rerun=False, dry_run=False):
    equation = yaml.safe_load(Path(equation_path).read_text())
    cfg = yaml.safe_load(Path(pinn_path).read_text())
    workers = cfg["runtime"].get("jobs", 1) if jobs is None else jobs
    threads = cfg["runtime"].get("threads_per_job", 1) if threads is None else threads
    if type(workers) is not int or workers < 1 or type(threads) is not int or threads < 1:
        raise ValueError("jobs e threads devem ser inteiros positivos")
    if resume and rerun:
        raise ValueError("Escolha resume OU rerun")
    variants = expand_grid(equation, cfg, sweeps, seeds, steps, device)
    tasks = []
    named = {"training.seed", "training.learning_rate", "data.count", "model.kind", "model.hidden",
             "model.blocks", "model.activation", "model.topology", "model.n_qubits", "model.n_layers",
             "model.circuit_type", "model.reuploading", "equation.reynolds", "equation.mode"}
    print(f"[Grade] {len(variants)} combinações; até {workers} simultâneas; {threads} thread(s) por processo.")
    for i, variant in enumerate(variants, 1):
        eq, effective = deepcopy(equation), deepcopy(cfg)
        effective.pop("sweep", None)
        for key, value in variant.items():
            set_parameter(eq, effective, key, value)
        Cylinder(**eq); validate_config(effective)
        visible = set(named)
        if effective["model"]["kind"] == "mlp":
            visible -= {"model.topology", "model.n_qubits", "model.n_layers", "model.circuit_type", "model.reuploading"}
        elif effective["model"]["kind"] != "hybrid":
            visible.discard("model.topology")
        # Parâmetros extras da grade também aparecem no nome, sem códigos opacos.
        label = "".join("_"+key.replace(".", "-")+"-"+re.sub(r"[^a-zA-Z0-9_.-]", "-", str(value))
                        for key, value in sorted(variant.items()) if key not in visible and
                        (key != "training.steps" or len({v.get(key) for v in variants}) > 1))
        print(f"  {i}: {variant or {'training.seed': effective['training']['seed']}}")
        tasks.append(dict(equation=str(Path(equation_path).resolve()), pinn=str(Path(pinn_path).resolve()),
                          parameters=variant, label=label, threads=threads, resume=resume, rerun=rerun))
    if dry_run:
        return dict(workers=workers, jobs=[dict(parameters=v, status="planned") for v in variants])
    folder = ROOT/cfg["runtime"]["output_dir"]/"sweeps"
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder/datetime.now().strftime("sweep_%Y%m%d_%H%M%S_%f.json")
    summary = dict(workers=workers, threads_per_job=threads,
                   equation=str(Path(equation_path).resolve()), pinn=str(Path(pinn_path).resolve()),
                   jobs=[dict(parameters=v, status="pending") for v in variants])
    save_json(summary_path, summary)
    if workers == 1:
        for i, task in enumerate(tasks):
            summary["jobs"][i] = run_job(task)
            save_json(summary_path, summary)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_job, task): i for i, task in enumerate(tasks)}
            for future in as_completed(futures):
                i = futures[future]
                try:
                    summary["jobs"][i] = future.result()
                except Exception as error:
                    summary["jobs"][i] = dict(parameters=variants[i], status="failed", error=str(error))
                save_json(summary_path, summary)
    failures = [r for r in summary["jobs"] if r["status"] == "failed"]
    print(f"[Grade] {len(tasks)-len(failures)} concluídas/reaproveitadas; {len(failures)} falhas. Resumo: {summary_path}")
    for failure in failures:
        print(f"  Falha {failure['parameters']}: {failure['error']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-test", type=Path, help="Pasta de uma execucao concluida; avalia o teste reservado sem treinar")
    parser.add_argument("--equation", type=Path, default=ROOT/"configs/equation.yaml")
    parser.add_argument("--pinn", type=Path, default=ROOT/"configs/pinn.yaml")
    parser.add_argument("--sweep", action="append", default=[], help="Ex.: model.hidden=[32,64]; aceita repetição")
    parser.add_argument("--jobs", type=int, help="Quantidade máxima de treinos simultâneos")
    parser.add_argument("--threads", type=int, help="Threads de CPU por treino")
    parser.add_argument("--dry-run", action="store_true", help="Lista as combinações sem treinar")
    parser.add_argument("--seeds", type=int, nargs="+", help="Seeds de treino; padrão: training.seed do YAML")
    parser.add_argument("--steps", type=int, help="Sobrescreve o orçamento de passos")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--resume", action="store_true", help="Retoma o checkpoint; permite aumentar --steps")
    existing.add_argument("--rerun", action="store_true", help="Começa outra execução em uma pasta nova")
    args = parser.parse_args()
    try:
        if args.final_test is not None:
            if args.resume or args.rerun or args.sweep or args.seeds or args.steps or args.dry_run:
                raise ValueError("--final-test nao pode ser combinado com opcoes de treinamento")
            final_test(args.final_test, device=args.device)
            parser.exit(0)
        summary = run_grid(args.equation, args.pinn, seeds=args.seeds, sweeps=args.sweep,
                           steps=args.steps, device=args.device, jobs=args.jobs, threads=args.threads,
                           resume=args.resume, rerun=args.rerun, dry_run=args.dry_run)
        if any(job["status"] == "failed" for job in summary["jobs"]):
            parser.exit(1)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Erro: {error}\n")
