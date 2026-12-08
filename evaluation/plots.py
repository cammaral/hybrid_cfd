"""Plots de arquivos já salvos. Não carrega checkpoint nem executa CFD/PINN."""
from copy import deepcopy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import yaml

from optimize.trainer import training_identity

ROOT = Path(__file__).resolve().parents[1]


def load_runs(equation_file, pinn_file, seeds, parameters=None, split="saved"):
    if split not in ("saved", "test"):
        raise ValueError("split deve ser saved ou test")
    equation = yaml.safe_load(Path(equation_file).read_text())
    cfg = yaml.safe_load(Path(pinn_file).read_text())
    from run_pinn import expand_grid, set_parameter
    seeds = list(dict.fromkeys(seeds))
    if not seeds:
        raise ValueError("Informe pelo menos uma seed")
    for key, value in (parameters or {}).items():
        set_parameter(equation, cfg, key, value)
        cfg.get("sweep", {}).pop(key, None)
    variants = expand_grid(equation, cfg, seeds=[seeds[0]])
    if len(variants) != 1:
        raise ValueError("A config contém várias combinações. Escolha uma em PARAMETROS no notebook, mantendo só as seeds variáveis.")
    cfg.pop("sweep", None)
    for key, value in variants[0].items():
        set_parameter(equation, cfg, key, value)
    if cfg["data"]["case"] is not None:
        cfg["data"]["case"] = str((ROOT/cfg["data"]["case"]).resolve())
    parent = ROOT/cfg["runtime"]["output_dir"]/f"re{equation['reynolds']:g}_{equation['mode']}"
    anchor = Path(pinn_file).parent/"run.json"
    protocol = json.loads(anchor.read_text()).get("identity", {}).get("protocol") if anchor.exists() else "stage1-v2"
    runs = []
    for seed in dict.fromkeys(seeds):
        requested = deepcopy(cfg); requested["training"]["seed"] = seed
        candidates = []
        for path in parent.glob("*/run.json"):
            state = json.loads(path.read_text())
            folder = path.parent
            if state["status"] != "completed" or not (folder/"metrics.json").exists():
                continue
            if state.get("identity", {}).get("protocol") != protocol:
                continue
            saved_eq = yaml.safe_load((folder/"equation.yaml").read_text())
            saved = yaml.safe_load((folder/"pinn.yaml").read_text())
            if saved_eq == equation and training_identity(saved) == training_identity(requested):
                candidates.append((state["steps"], path.stat().st_mtime_ns, folder, saved, state))
        if not candidates:
            print(f"Seed {seed}: nenhum resultado concluído com essas configurações.")
            continue
        _, _, folder, saved, state = max(candidates, key=lambda item: item[:2])
        prefix = "test_" if split == "test" and protocol == "stage1-v2" else ""
        if not (folder/f"{prefix}metrics.json").exists():
            print(f"Seed {seed}: teste final ainda não foi executado.")
            continue
        metrics = json.loads((folder/f"{prefix}metrics.json").read_text())
        history = np.atleast_1d(np.genfromtxt(folder/"history.csv", delimiter=",", names=True))
        runs.append(dict(seed=seed, folder=folder, equation=equation, config=saved,
                         steps=state["steps"], history=history,
                         metrics=metrics, protocol=protocol,
                         evaluation_file=folder/f"{prefix}evaluation.npz"))
        print(f"Seed {seed} | {state['steps']} passos | {metrics.get('split', 'held_out')} | {folder.name}")
    if not runs:
        raise ValueError("Nenhum resultado encontrado. Confira os YAMLs, seeds e output_dir.")
    return runs


def plot_history(runs, term="total"):
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for run in runs:
        h = run["history"]
        ax.plot(h["step"], np.ma.masked_less_equal(h[term], 0), label=f"seed {run['seed']}")
    ax.set(xlabel="Passo", ylabel=term, yscale="log", title="Loss de treinamento")
    ax.legend(); ax.grid(alpha=.2)
    return fig



def plot_loss_terms(runs):
    """Contribuição ponderada de cada termo à loss total, uma coluna por seed."""
    groups = {"Equações": ("pde_u", "pde_v", "continuity"),
              "Contornos e inicial": ("inlet", "walls", "cylinder", "outlet", "initial"),
              "Supervisão CFD": ("data_u", "data_v", "data_p")}
    fig, axes = plt.subplots(3, len(runs), figsize=(max(8, 4*len(runs)), 8),
                             layout="constrained", squeeze=False, sharex=True)
    for col, run in enumerate(runs):
        h = run["history"]
        weights = run["config"]["training"]["loss_weights"]
        for row, (group, names) in enumerate(groups.items()):
            ax = axes[row, col]
            for name in names:
                values = h[name]*weights[name]
                if np.any(values > 0):
                    ax.plot(h["step"], np.ma.masked_less_equal(values, 0), label=name)
            ax.set(yscale="log", ylabel="Loss ponderada", title=f"{group} — seed {run['seed']}")
            ax.grid(alpha=.2)
            if ax.lines:
                ax.legend(fontsize=8)
            else:
                ax.text(.5, .5, "Termos inativos / iguais a zero", ha="center", transform=ax.transAxes)
        axes[-1, col].set_xlabel("Passo")
    return fig


def plot_error_boxes(runs, metric="rmse"):
    """Uma métrica de teste por seed; uma caixa por modelo e campo."""
    groups = runs if isinstance(runs, dict) else {"PINN": runs}
    all_runs = [r for group in groups.values() for r in group]
    if not all_runs:
        raise ValueError("Nenhuma seed concluída para os boxplots")
    if len({r["steps"] for r in all_runs}) != 1:
        raise ValueError("Compare modelos e seeds com o mesmo número de passos")
    sources = [json.loads((r["folder"]/"reference.json").read_text()) for r in all_runs]
    if any(source != sources[0] for source in sources[1:]):
        raise ValueError("Compare modelos e seeds com a mesma referência e partição de teste")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, field in zip(axes, ("u", "v", "p")):
        for position, (label, group) in enumerate(groups.items(), 1):
            values = [r["metrics"]["fields"][field][metric] for r in group]
            if any(v is None for v in values):
                raise ValueError(f"{metric} indefinida para {field}")
            if len(values) > 1:
                ax.boxplot([values], positions=[position], widths=.5, patch_artist=True,
                           boxprops=dict(facecolor="lightsteelblue"), medianprops=dict(color="black"))
            offsets = np.linspace(-.08, .08, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(position+offsets, values, s=25, color="tab:orange", zorder=3)
        ax.set_xticks(range(1, len(groups)+1),
                      [f"{name}\n{len(group)} seed(s)" for name, group in groups.items()])
        unit = "adimensional" if metric == "relative_l2" else ("Pa" if field == "p" else "m/s")
        ax.set(ylabel=f"{metric} ({unit})", title=field)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Variação entre seeds — cada ponto representa uma execução")
    return fig


def plot_metrics(runs, metric="rmse"):
    if len({r["steps"] for r in runs}) != 1:
        raise ValueError("Use o mesmo número de passos para comparar métricas entre seeds.")
    if any(not r["metrics"]["reference_available"] for r in runs):
        raise ValueError("Métricas CFD exigem uma referência na execução salva.")
    # A média só é comparável quando o conjunto reservado é o mesmo.
    sources = [json.loads((r["folder"]/"reference.json").read_text()) for r in runs]
    if any(source != sources[0] for source in sources[1:]):
        raise ValueError("As seeds usam referências/partições diferentes; não serão agregadas.")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    for i, field in enumerate(("u", "v", "p")):
        values = [r["metrics"]["fields"][field][metric] for r in runs]
        if any(v is None for v in values):
            axes[i].set_title(f"{field}: métrica indefinida"); continue
        mean = np.mean(values)
        axes[i].plot(range(len(runs)), values, "o")
        axes[i].axhline(mean, color="black", label=f"média {mean:.3g}")
        if len(runs) > 1:
            std = np.std(values, ddof=1)
            axes[i].axhspan(mean-std, mean+std, alpha=.15, label=f"desvio {std:.3g}")
        axes[i].set_xticks(range(len(runs)), [str(r["seed"]) for r in runs])
        unit = "adimensional" if metric == "relative_l2" else ("Pa" if field == "p" else "m/s")
        axes[i].set(xlabel="Seed", ylabel=f"{metric} ({unit})", title=f"{field} — {len(runs)} seed(s)")
        axes[i].legend(fontsize=8)
    return fig


def plot_fields(runs, field="speed", seed=None, time=None, streamlines=True,
                resolution=600, xlim=None, ylim=None):
    selected = runs if seed is None else [r for r in runs if r["seed"] == seed]
    if not selected:
        raise ValueError("A seed escolhida não foi carregada")
    if len({r["steps"] for r in selected}) != 1:
        raise ValueError("A média dos campos exige seeds com o mesmo número de passos")
    frames = []
    for run in selected:
        with np.load(run.get("evaluation_file", run["folder"]/"evaluation.npz")) as data:
            frames.append({key: data[key] for key in ("x", "expected", "predicted", "indices")})
    first = frames[0]
    for frame in frames[1:]:
        for key in ("x", "expected", "indices"):
            if not np.array_equal(frame[key], first[key]):
                raise ValueError("As seeds não foram avaliadas nos mesmos pontos CFD")
    x, expected = first["x"], first["expected"]
    predicted = np.mean([f["predicted"] for f in frames], axis=0)
    mask = np.ones(len(x), dtype=bool)
    if x.shape[1] == 3:
        time = x[:, 2].max() if time is None else time
        mask = np.isclose(x[:, 2], time, rtol=0, atol=1e-8)
        if not mask.any():
            raise ValueError(f"Tempo indisponível. Salvos: {np.unique(x[:, 2])}")
    if field == "speed":
        reference, prediction = np.linalg.norm(expected[:, :2], axis=1), np.linalg.norm(predicted[:, :2], axis=1)
    else:
        index = {"u": 0, "v": 1, "p": 2}[field]
        reference, prediction = expected[:, index], predicted[:, index]
    x, expected, predicted = x[mask], expected[mask], predicted[mask]
    reference, prediction = reference[mask], prediction[mask]
    eq = selected[0]["equation"]
    center = np.array([eq["center_x"], eq["center_y"]])
    radius = eq["diameter"]/2
    xlim = (0, eq["length"]) if xlim is None else xlim
    ylim = (0, eq["height"]) if ylim is None else ylim

    # Triângulos que atravessam o sólido não participam da interpolação.
    tri = mtri.Triangulation(x[:, 0], x[:, 1])
    vertices = x[tri.triangles, :2]
    a, b = vertices, np.roll(vertices, -1, axis=1)
    edge = b-a
    fraction = np.clip(np.sum((center-a)*edge, axis=2)/np.sum(edge**2, axis=2), 0, 1)
    closest = a+fraction[..., None]*edge
    crosses = np.any(np.linalg.norm(closest-center, axis=2) < radius*(1-1e-8), axis=1)
    inside = np.linalg.norm(vertices.mean(axis=1)-center, axis=1) < radius
    tri.set_mask(crosses | inside)
    gx = np.linspace(*xlim, resolution)
    gy = np.linspace(*ylim, max(80, round(resolution*(ylim[1]-ylim[0])/(xlim[1]-xlim[0]))))
    xx, yy = np.meshgrid(gx, gy)
    solid = (xx-center[0])**2+(yy-center[1])**2 <= radius**2
    values = [reference, prediction, np.abs(prediction-reference)]
    grids = [np.ma.masked_where(solid, mtri.LinearTriInterpolator(tri, v)(xx, yy)) for v in values]
    low, high = min(reference.min(), prediction.min()), max(reference.max(), prediction.max())
    diverging = field != "speed" and low < 0 < high
    if diverging:
        low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
    if low == high:
        high = low + max(1e-12, abs(low)*1e-6)
    unit = "Pa" if field == "p" else "m/s"
    symbol = {"speed": "|U|", "u": "u", "v": "v", "p": "p"}[field]
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.8), layout="constrained", sharex=True, sharey=True)
    for i, (ax, grid, title) in enumerate(zip(axes, grids, ("CFD", "PINN", "Erro absoluto"))):
        levels = np.linspace(low, high, 41) if i < 2 else np.linspace(0, max(values[2].max(), 1e-12), 41)
        cmap = ("RdBu_r" if diverging else "viridis") if i < 2 else "magma"
        artist = ax.contourf(xx, yy, grid, levels=levels, cmap=cmap, extend="neither")
        if streamlines and field != "p" and i < 2:
            velocity = expected if i == 0 else predicted
            uv = [np.ma.masked_where(solid, mtri.LinearTriInterpolator(tri, velocity[:, j])(xx, yy)) for j in (0, 1)]
            ax.streamplot(gx, gy, *uv, color="white", density=1.2, linewidth=.45, arrowsize=.65)
        ax.add_patch(plt.Circle(center, radius, facecolor="white", edgecolor="black", linewidth=.8, zorder=5))
        ax.set(xlim=xlim, ylim=ylim, aspect="equal", ylabel="y (m)")
        ax.set_title(f"({chr(97+i)}) {title}", loc="left", fontsize=10)
        ax.tick_params(direction="in", top=True, right=True, labelsize=9)
        fig.colorbar(artist, ax=ax, label=f"{symbol if i < 2 else '|erro|'} ({unit})", pad=.015, fraction=.025, aspect=22)
    axes[-1].set_xlabel("x (m)")
    label = f"seed {seed}" if seed is not None else f"média de {len(selected)} seed(s)"
    time_label = f"; t = {time:g} s" if x.shape[1] == 3 else ""
    fig.suptitle(f"{symbol} — Re = {eq['reynolds']:g}; {label}{time_label}\n"
                 f"Cilindro: centro ({center[0]:g}, {center[1]:g}) m; D = {2*radius:g} m", fontsize=11)
    return fig
