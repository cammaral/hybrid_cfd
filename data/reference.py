"""Referência nativa do OpenFOAM e partição fixa de supervisão/teste."""
import json
import math
from pathlib import Path
import re

import numpy as np


def read_field(path, components):
    text = Path(path).read_text()
    if re.search(r"format\s+binary", text):
        raise ValueError("A referência precisa usar campos ASCII")
    match = re.search(r"internalField\s+nonuniform\s+List<[^>]+>\s+(\d+)\s*\((.*?)\)\s*;", text, re.S)
    if match is None:
        raise ValueError(f"Campo ASCII nonuniform ausente: {path}")
    data = np.fromstring(match[2].replace("(", " ").replace(")", " "), sep=" ")
    if len(data) != int(match[1])*components or not np.isfinite(data).all():
        raise ValueError(f"Campo inválido: {path}")
    return data.reshape(-1, components)


def load_reference(problem, config):
    if config["case"] is None:
        return None
    case = Path(config["case"])
    saved = json.loads((case / "config_used.json").read_text())
    for key in ("reynolds", "mean_velocity", "density", "length", "height", "center_x", "center_y", "diameter"):
        if not math.isclose(saved[key], getattr(problem, key), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"CFD e equação diferem em {key}")
    if saved["mode"] != problem.mode or not math.isclose(saved["nu"], problem.viscosity, rel_tol=1e-9):
        raise ValueError("Modo/viscosidade do CFD incompatível com a equação")
    summary = json.loads((case / "resumo.json").read_text())
    if not summary["completed"] or (problem.mode == "steady" and not summary["steady_converged"]):
        raise ValueError("CFD não terminou ou não convergiu")
    times = sorted([p for p in case.iterdir() if (p / "U").is_file() and p.name != "0"], key=lambda p: float(p.name))
    selected = [times[-1]] if config["times"] == "latest" else [case / str(t) for t in config["times"]]
    if not selected or any(t not in times for t in selected):
        raise ValueError("Tempos CFD ausentes; use latest ou uma lista de nomes de pastas")
    if problem.mode == "steady" and len(selected) != 1:
        raise ValueError("Use apenas o campo final convergido para o estacionário")
    if problem.mode == "steady" and selected[0] != times[-1]:
        raise ValueError("O estacionário exige o último campo convergido")
    centres = selected[-1] / "C"
    if not centres.exists():
        from run_cfd import execute
        execute(["postProcess", "-case", case.resolve(), "-func", "writeCellCentres",
                 "-time", selected[-1].name], case, "log.pinn_centres")
    xy = read_field(centres, 3)[:, :2]
    xs, ys = [], []
    files = [case / "config_used.json", centres]
    for time in selected:
        x = xy
        if problem.mode == "transient":
            if float(time.name) > problem.end_time:
                raise ValueError("Tempo CFD fora do intervalo da PINN")
            x = np.column_stack([xy, np.full(len(xy), float(time.name))])
        uv = read_field(time / "U", 3)[:, :2]
        pressure = problem.density * read_field(time / "p", 1)
        if len(x) != len(uv) or len(x) != len(pressure):
            raise ValueError("Campos CFD e centros com tamanhos diferentes")
        xs.append(x); ys.append(np.column_stack([uv, pressure]))
        files.extend(time / name for name in ("U", "p"))
    x, y = np.concatenate(xs), np.concatenate(ys)
    fraction = config["test_fraction"]
    if not 0 < fraction < 1 or len(x) < 2:
        raise ValueError("Exigido 0 < test_fraction < 1 e pelo menos 2 pontos")
    indices = np.random.default_rng(config["seed"]).permutation(len(x))
    ntest = min(len(x)-1, max(1, int(len(x)*fraction)))
    return dict(x=x, y=y, test_indices=indices[:ntest], train_indices=indices[ntest:],
                source=dict(case=str(case.resolve()), times=[p.name for p in selected],
                            files=[dict(path=str(f.relative_to(case)), size=f.stat().st_size,
                                        modified_ns=f.stat().st_mtime_ns) for f in files],
                            test_fraction=fraction, seed=config["seed"]))


def select_supervision(reference, count):
    if reference is None:
        if count != 0:
            raise ValueError("Supervisão exige um caso CFD; use count=0 sem referência")
        return None
    pool = reference["train_indices"]
    if count != "all" and (type(count) is not int or not 0 <= count <= len(pool)):
        raise ValueError(f"data.count deve estar entre 0 e {len(pool)}, ou all")
    ids = pool if count == "all" else pool[:count]
    return dict(x=reference["x"][ids], y=reference["y"][ids], indices=ids)
