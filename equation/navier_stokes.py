"""Navier–Stokes 2D incompressível; pressão física (estática relativa) em Pa."""
import torch


def gradient(field, coordinates):
    # Também aceita campos constantes/lineares em soluções analíticas de teste.
    if not field.requires_grad:
        return coordinates * 0
    result = torch.autograd.grad(field.sum(), coordinates, create_graph=True,
                                 retain_graph=True, allow_unused=True)[0]
    return coordinates * 0 if result is None else result


def residuals(model, coordinates, problem):
    """Retorna [momento_x, momento_y, continuidade], adimensionais.

    Coordenadas e saídas do modelo em SI. Divide o momento por U²/D e a
    continuidade por U/D para não comparar resíduos com unidades diferentes.
    """
    state = model(coordinates)
    u, v = state[:, 0], state[:, 1]
    du, dv, dp = [gradient(state[:, i], coordinates) for i in range(3)]
    lap_u = gradient(du[:, 0], coordinates)[:, 0] + gradient(du[:, 1], coordinates)[:, 1]
    lap_v = gradient(dv[:, 0], coordinates)[:, 0] + gradient(dv[:, 1], coordinates)[:, 1]
    ru = u*du[:, 0] + v*du[:, 1] + dp[:, 0]/problem.density - problem.viscosity*lap_u
    rv = u*dv[:, 0] + v*dv[:, 1] + dp[:, 1]/problem.density - problem.viscosity*lap_v
    if problem.mode == "transient":
        ru, rv = ru + du[:, 2], rv + dv[:, 2]
    scale = problem.mean_velocity**2 / problem.diameter
    div = (du[:, 0] + dv[:, 1]) * problem.diameter / problem.mean_velocity
    return torch.stack([ru/scale, rv/scale, div], dim=1)
