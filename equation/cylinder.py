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
    """Coordenadas SI → rede normalizada → (u,v,p) em m/s, m/s, Pa.

    A transformação fica no grafo: autograd aplica a regra da cadeia.
    Escalas de saída: U, U, rho U². Não impõe contornos por construção.
    """
    def __init__(self, model, problem, input_normalization="minmax"):
        super().__init__()
        self.model = model
        self.input_normalization = input_normalization
        if input_normalization == "minmax":
            scales = [problem.length, problem.height]
            center = [0., 0.]
        elif input_normalization == "diameter":
            scales = [problem.diameter, problem.diameter]
            center = [problem.center_x, problem.center_y]
        elif input_normalization == "height":
            scales = [problem.height, problem.height]
            center = [problem.length/2, problem.height/2]
        else:
            raise ValueError("input_normalization: minmax, diameter ou height")
        if problem.input_dim == 3:
            scales.append(problem.end_time)
        parameter = next(model.parameters())
        self.register_buffer("input_scale", torch.tensor(scales, dtype=parameter.dtype, device=parameter.device))
        # Centro determinado pela configuração; não altera checkpoints antigos.
        self.register_buffer("input_center", torch.tensor(center, dtype=parameter.dtype, device=parameter.device), persistent=False)
        u = problem.mean_velocity
        self.register_buffer("output_scale", torch.tensor([u, u, problem.density*u*u], dtype=parameter.dtype, device=parameter.device))

    def forward(self, x):
        if self.input_normalization == "minmax":
            z = 2*x/self.input_scale-1
        else:
            z = (x[..., :2]-self.input_center)/self.input_scale[:2]
            if x.shape[-1] == 3:
                z = torch.cat((z, 2*x[..., 2:]/self.input_scale[2:]-1), dim=-1)
        return self.model(z) * self.output_scale
