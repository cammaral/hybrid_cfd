"""Termos da PINN, todos calculados com escalas adimensionais."""
import torch
from equation.navier_stokes import gradient, residuals


LOSS_NAMES = ("pde_u", "pde_v", "continuity", "inlet", "walls", "cylinder",
              "outlet", "initial", "data_u", "data_v", "data_p")


def compute_loss(model, problem, points, supervised, weights):
    U, P = problem.mean_velocity, problem.density*problem.mean_velocity**2
    residual = residuals(model, points["interior"], problem)
    terms = {name: residual[:, i].square().mean()
             for i, name in enumerate(("pde_u", "pde_v", "continuity"))}
    inlet = model(points["inlet"])[:, :2] / U
    target = torch.stack([problem.inlet(points["inlet"][:, 1])/U,
                          torch.zeros_like(inlet[:, 0])], 1)
    terms["inlet"] = (inlet-target).square().mean()
    for name in ("walls", "cylinder"):
        terms[name] = (model(points[name])[:, :2]/U).square().mean()
    x = points["outlet"]
    outlet = model(x)
    ux = gradient(outlet[:, 0], x)[:, 0]*problem.diameter/U
    vx = gradient(outlet[:, 1], x)[:, 0]*problem.diameter/U
    terms["outlet"] = ux.square().mean() + vx.square().mean() + (outlet[:, 2]/P).square().mean()
    zero = residual.new_zeros(())
    # Mesmo estado inicial interno do CFD: fluido em repouso. Pressão não
    # recebe condição inicial; é determinada pelas equações e pela saída.
    terms["initial"] = ((model(points["initial"])[:, :2]/U).square().mean()
                        if problem.mode == "transient" else zero)
    if supervised is not None and len(supervised["x"]):
        scale = residual.new_tensor([U, U, P])
        error = (model(supervised["x"])-supervised["y"]) / scale
        for i, name in enumerate(("data_u", "data_v", "data_p")):
            terms[name] = error[:, i].square().mean()
    else:
        terms.update(data_u=zero, data_v=zero, data_p=zero)
    total = sum(weights[name]*terms[name] for name in LOSS_NAMES)
    return total, terms
