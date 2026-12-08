"""Stationary 2D incompressible NS, Reynolds is an input parameter.

Kinematic pressure p [m^2 s^-2]: u du/dx + v du/dy + dp/dx - nu Laplace(u)=0.
Nu(Re) = U_mean * D / Re. Derivatives w.r.t. Re are NOT part of NS residual.
"""
from __future__ import annotations
import torch


def gradient(y, x):
    return torch.autograd.grad(
        y.sum(), x, create_graph=True, retain_graph=True
    )[0]


def residual(net, coords, geo):
    coords = coords.detach().requires_grad_(True)
    pred = net(coords)
    u, v, p = pred.unbind(dim=-1)
    du, dv, dp = (gradient(pred[:, k], coords) for k in range(3))
    duxx = gradient(du[:, 0], coords)[:, 0]
    duyy = gradient(du[:, 1], coords)[:, 1]
    dvxx = gradient(dv[:, 0], coords)[:, 0]
    dvyy = gradient(dv[:, 1], coords)[:, 1]
    nu = geo['mean_velocity'] * geo['diameter'] / coords[:, 2]
    rx = u * du[:, 0] + v * du[:, 1] + dp[:, 0] - nu * (duxx + duyy)
    ry = u * dv[:, 0] + v * dv[:, 1] + dp[:, 1] - nu * (dvxx + dvyy)
    rc = du[:, 0] + dv[:, 1]
    U = geo['mean_velocity']; D = geo['diameter']
    return torch.stack((rx / (U*U/D), ry / (U*U/D), rc / (U/D)), dim=-1)


def inlet_profile(y, geo):
    H = geo['height']; U = geo['mean_velocity']
    return 6.0 * U * y * (H-y) / (H*H)
