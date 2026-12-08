"""Seleção de dispositivo para CPU, CUDA e Apple MPS.

Ao solicitar ``gpu`` ou ``auto`` a prioridade é:

    CUDA -> MPS -> CPU

O pequeno teste de MPS evita selecionar a GPU Apple quando as operações
complexas necessárias ao simulador state-vector não estão disponíveis.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

import torch as tc


def _mps_backend_available() -> bool:
    return bool(
        hasattr(tc.backends, "mps")
        and tc.backends.mps.is_built()
        and tc.backends.mps.is_available()
    )


@lru_cache(maxsize=1)
def mps_supports_statevector_autograd() -> bool:
    """Testa as operações mínimas do state-vector e segunda derivada no MPS."""
    if not _mps_backend_available():
        return False

    try:
        x = tc.tensor([[0.31]], device="mps", dtype=tc.float32, requires_grad=True)
        c = tc.cos(x / 2)
        s = tc.sin(x / 2)
        gate = tc.stack(
            (
                tc.stack((c[:, 0], -1j * s[:, 0]), dim=-1),
                tc.stack((-1j * s[:, 0], c[:, 0]), dim=-1),
            ),
            dim=-2,
        ).to(tc.complex64)
        state = tc.zeros((1, 2), device="mps", dtype=tc.complex64)
        state[:, 0] = 1.0
        state = tc.einsum("bij,bj->bi", gate, state)
        state = state.index_select(1, tc.tensor([1, 0], device="mps"))
        value = state.abs().square().sum(dim=1, keepdim=True) + tc.sin(x)
        grad = tc.autograd.grad(value.sum(), x, create_graph=True)[0]
        second = tc.autograd.grad(grad.sum(), x)[0]
        tc.mps.synchronize()
        _ = float(second.detach().cpu())
        return True
    except Exception:
        return False



def pick_torch_device(prefer: str | tc.device = "cpu") -> tc.device:
    """Resolve o dispositivo PyTorch.

    Valores aceitos:

    - ``cpu``: força CPU;
    - ``gpu`` ou ``auto``: CUDA, depois MPS, depois CPU;
    - ``cuda``: CUDA quando disponível, senão CPU;
    - ``mps``: MPS compatível quando disponível, senão CPU.
    """
    if isinstance(prefer, tc.device):
        prefer = prefer.type
    prefer = str(prefer or "cpu").lower()

    if prefer in {"gpu", "auto"}:
        if tc.cuda.is_available():
            return tc.device("cuda")
        if mps_supports_statevector_autograd():
            return tc.device("mps")
        warnings.warn(
            "Nenhuma GPU compatível foi encontrada; usando CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return tc.device("cpu")

    if prefer == "cuda":
        if tc.cuda.is_available():
            return tc.device("cuda")
        warnings.warn("CUDA indisponível; usando CPU.", RuntimeWarning, stacklevel=2)
        return tc.device("cpu")

    if prefer == "mps":
        if mps_supports_statevector_autograd():
            return tc.device("mps")
        warnings.warn(
            "MPS indisponível ou sem suporte às operações complexas/segunda "
            "derivada necessárias; usando CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return tc.device("cpu")

    if prefer == "cpu":
        return tc.device("cpu")

    raise ValueError("device deve ser 'cpu', 'gpu', 'auto', 'cuda' ou 'mps'.")


def synchronize_device(device: str | tc.device) -> None:
    """Sincroniza CUDA/MPS para cronometração correta."""
    resolved = tc.device(device)
    if resolved.type == "cuda":
        tc.cuda.synchronize(resolved)
    elif resolved.type == "mps":
        tc.mps.synchronize()


def pick_pl_backend(_device_pref: str = "cpu"):
    return "default.qubit"


def pick_diff_method(_backend: str = "default.qubit"):
    return "backprop"
