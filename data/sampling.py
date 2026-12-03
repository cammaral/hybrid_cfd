"""Amostragem uniforme: interior sem o sólido, contornos e condição inicial."""
import numpy as np
import torch


def sample_points(problem, counts, seed, device="cpu", dtype=torch.float32):
    rng = np.random.default_rng(seed)
    names = ("interior", "inlet", "walls", "cylinder", "outlet")
    for name in (*names, "initial"):
        n = counts.get(name, 0)
        if type(n) is not int or n < (1 if name in names or problem.mode == "transient" else 0):
            raise ValueError(f"Quantidade inválida: sampling.{name}")

    def interior(n):
        chunks = []; total = 0
        while total < n:
            xy = rng.uniform([0, 0], [problem.length, problem.height], size=(max(n-total, 16), 2))
            xy = xy[((xy-[problem.center_x, problem.center_y])**2).sum(1) > (problem.diameter/2)**2]
            chunks.append(xy); total += len(xy)
        return np.concatenate(chunks)[:n]

    points = {"interior": interior(counts["interior"])}
    for name in ("inlet", "outlet"):
        n = counts[name]
        points[name] = np.column_stack([np.full(n, 0 if name == "inlet" else problem.length),
                                         rng.uniform(0, problem.height, n)])
    n = counts["walls"]
    points["walls"] = np.column_stack([rng.uniform(0, problem.length, n), np.repeat([0., problem.height], [n//2, n-n//2])])
    angle = (np.arange(counts["cylinder"]) * 2*np.pi/counts["cylinder"]
             + rng.uniform(0, 2*np.pi/counts["cylinder"]))
    points["cylinder"] = np.column_stack([problem.center_x+problem.diameter/2*np.cos(angle),
                                           problem.center_y+problem.diameter/2*np.sin(angle)])
    if problem.mode == "transient":
        points = {name: np.column_stack([xy, rng.uniform(0, problem.end_time, len(xy))])
                  for name, xy in points.items()}
        xy = interior(counts["initial"])
        points["initial"] = np.column_stack([xy, np.zeros(len(xy))])
    return {name: torch.tensor(values, device=device, dtype=dtype,
                               requires_grad=name in ("interior", "outlet"))
            for name, values in points.items()}
