"""Problema físico em unidades SI e escalas usadas pela PINN."""
from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class Cylinder:
    reynolds: float = 20.0
    mode: str = "steady"
    length: float = 2.2
    height: float = 0.41
    center_x: float = 0.2
    center_y: float = 0.2
    diameter: float = 0.1
    mean_velocity: float = 0.2
    density: float = 1.0
    end_time: float = 40.0

    def __post_init__(self):
        if self.mode not in ("steady", "transient"):
            raise ValueError("mode: steady ou transient")
        for name, value in vars(self).items():
            if name != "mode" and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} deve ser positivo e finito")
        r = self.diameter / 2
        if not (r < self.center_x < self.length-r and r < self.center_y < self.height-r):
            raise ValueError("O cilindro deve estar dentro do canal")

    @property
    def viscosity(self):
        return self.mean_velocity * self.diameter / self.reynolds

    @property
    def input_dim(self):
        return 3 if self.mode == "transient" else 2

    def inlet(self, y):
        return 6 * self.mean_velocity * y * (self.height-y) / self.height**2


class ScaledModel(nn.Module):
    """Coordenadas SI → rede em [-1,1] → (u,v,p) em m/s, m/s, Pa.

    A transformação fica no grafo: autograd aplica a regra da cadeia.
    Escalas de saída: U, U, rho U². Não impõe contornos por construção.
    """
    def __init__(self, model, problem):
        super().__init__()
        self.model = model
        scales = [problem.length, problem.height]
        if problem.input_dim == 3:
            scales.append(problem.end_time)
        parameter = next(model.parameters())
        self.register_buffer("input_scale", torch.tensor(scales, dtype=parameter.dtype, device=parameter.device))
        u = problem.mean_velocity
        self.register_buffer("output_scale", torch.tensor([u, u, problem.density*u*u], dtype=parameter.dtype, device=parameter.device))

    def forward(self, x):
        return self.model(2*x/self.input_scale-1) * self.output_scale
