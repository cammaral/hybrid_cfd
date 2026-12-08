"""Choose one PyTorch device for an entire experiment, no silent fallback.

The classical PINN only needs real tensors. Quantum state-vector compatibility
is checked by running the actual hybrid backend, not by blocking MPS in advance.
"""
from __future__ import annotations

import torch


def pick_torch_device(prefer: str | torch.device = "auto") -> torch.device:
    """Select CUDA > MPS > CPU for auto; fail if an explicit device is absent."""
    name = str(prefer or "auto").lower()
    if name in ("auto", "gpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but is unavailable")
        return torch.device(name)
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but is unavailable")
        return torch.device("mps")
    raise ValueError("device must be auto, gpu, cpu, cuda, cuda:N or mps")


def synchronize_device(device: str | torch.device) -> None:
    d = torch.device(device)
    if d.type == "cuda":
        torch.cuda.synchronize(d)
    elif d.type == "mps":
        torch.mps.synchronize()


def pick_pl_backend(_device_pref: str = "cpu"):
    return "default.qubit"


def pick_diff_method(_backend: str = "default.qubit"):
    return "backprop"
