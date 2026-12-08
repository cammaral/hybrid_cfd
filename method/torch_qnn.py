"""State-vector quantum layers written only with PyTorch.

This module mirrors the 1D PennyLane models in :mod:`method.qnn`:

* ``qml.AngleEmbedding`` with its default RX rotations;
* ``qml.StronglyEntanglingLayers`` with default ranges;
* local Z measurements for QNN;
* the same Z/Y/X k-body correlator order used by CQNN.

All operations stay in PyTorch autograd. CPU/CUDA use native complex tensors;
MPS uses equivalent real/imaginary float32 tensors to avoid missing complex kernels.
Both paths support first and second derivatives with respect to PINN inputs.

This is a state-vector simulator, not quantum hardware execution.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable, Sequence

import torch
import torch.nn as nn
from utils.device import pick_torch_device


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.float64:
        return torch.complex128
    if dtype == torch.float32:
        return torch.complex64
    raise TypeError("Use torch.float32 or torch.float64.")


def _rx(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    c = torch.cos(angle / 2)
    s = torch.sin(angle / 2)
    row0 = torch.stack((c, -1j * s), dim=-1)
    row1 = torch.stack((-1j * s, c), dim=-1)
    return torch.stack((row0, row1), dim=-2).to(complex_dtype)


def _ry(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    c = torch.cos(angle / 2)
    s = torch.sin(angle / 2)
    row0 = torch.stack((c, -s), dim=-1)
    row1 = torch.stack((s, c), dim=-1)
    return torch.stack((row0, row1), dim=-2).to(complex_dtype)


def _rz(angle: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    zero = torch.zeros_like(angle, dtype=complex_dtype)
    p0 = torch.exp((-0.5j * angle).to(complex_dtype))
    p1 = torch.exp((0.5j * angle).to(complex_dtype))
    row0 = torch.stack((p0, zero), dim=-1)
    row1 = torch.stack((zero, p1), dim=-1)
    return torch.stack((row0, row1), dim=-2)


def _rot(phi: torch.Tensor, theta: torch.Tensor, omega: torch.Tensor,
         complex_dtype: torch.dtype) -> torch.Tensor:
    """PennyLane ``Rot(phi, theta, omega)`` matrix."""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    m00 = torch.exp((-0.5j * (phi + omega)).to(complex_dtype)) * c
    m01 = -torch.exp((0.5j * (phi - omega)).to(complex_dtype)) * s
    m10 = torch.exp((-0.5j * (phi - omega)).to(complex_dtype)) * s
    m11 = torch.exp((0.5j * (phi + omega)).to(complex_dtype)) * c
    return torch.stack(
        (torch.stack((m00, m01)), torch.stack((m10, m11)))
    ).to(complex_dtype)


def _apply_single_qubit_gate(
    state: torch.Tensor,
    gate: torch.Tensor,
    wire: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply a fixed or batched 2x2 gate to a batched state vector."""
    batch = state.shape[0]
    shaped = state.reshape(batch, *([2] * n_qubits))
    target_axis = wire + 1  # axis 0 is the batch axis; wire 0 is MSB.
    permutation = [0] + [
        axis for axis in range(1, n_qubits + 1) if axis != target_axis
    ] + [target_axis]
    moved = shaped.permute(permutation)

    if gate.ndim == 2:
        updated = torch.einsum("ij,b...j->b...i", gate, moved)
    elif gate.ndim == 3:
        if gate.shape[0] != batch:
            raise ValueError("Batched gate and state must have the same batch size.")
        updated = torch.einsum("bij,b...j->b...i", gate, moved)
    else:
        raise ValueError("Gate must have shape (2,2) or (batch,2,2).")

    inverse = [0] * len(permutation)
    for new_axis, old_axis in enumerate(permutation):
        inverse[old_axis] = new_axis
    return updated.permute(inverse).reshape(batch, 2**n_qubits)


# MPS uses real-valued state components because support for complex-valued
# torch.stack / einsum / backward is incomplete on some Metal/PyTorch builds.
# This is algebraically the SAME state-vector circuit, not a CPU fallback.
def _rx_real_pair(angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    z = torch.zeros_like(c)
    return (torch.stack((torch.stack((c, z), -1),
                         torch.stack((z, c), -1)), -2),
            torch.stack((torch.stack((z, -s), -1),
                         torch.stack((-s, z), -1)), -2))


def _rot_real_pair(phi: torch.Tensor, theta: torch.Tensor,
                   omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    a, b = (phi + omega) / 2, (phi - omega) / 2
    # PennyLane Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
    gr = torch.stack((torch.stack((c * torch.cos(a), -s * torch.cos(b)), -1),
                      torch.stack((s * torch.cos(b), c * torch.cos(a)), -1)), -2)
    gi = torch.stack((torch.stack((-c * torch.sin(a), -s * torch.sin(b)), -1),
                      torch.stack((-s * torch.sin(b), c * torch.sin(a)), -1)), -2)
    return gr, gi


def _apply_single_gate_real_pair(
    state_real: torch.Tensor, state_imag: torch.Tensor,
    gate_real: torch.Tensor, gate_imag: torch.Tensor,
    wire: int, n_qubits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = state_real.shape[0]
    target_axis = wire + 1
    permutation = [0] + [i for i in range(1, n_qubits + 1)
                          if i != target_axis] + [target_axis]
    real = state_real.reshape(batch, *([2] * n_qubits)).permute(permutation)
    imag = state_imag.reshape(batch, *([2] * n_qubits)).permute(permutation)
    if gate_real.ndim == 2:
        pattern = 'ij,b...j->b...i'
    elif gate_real.ndim == 3:
        if gate_real.shape[0] != batch:
            raise ValueError('Batched gate and state need same batch size.')
        pattern = 'bij,b...j->b...i'
    else:
        raise ValueError('Gate needs shape (2,2) or (batch,2,2).')
    next_real = (torch.einsum(pattern, gate_real, real)
                 - torch.einsum(pattern, gate_imag, imag))
    next_imag = (torch.einsum(pattern, gate_real, imag)
                 + torch.einsum(pattern, gate_imag, real))
    inverse = [0] * len(permutation)
    for new, old in enumerate(permutation):
        inverse[old] = new
    return (next_real.permute(inverse).reshape(batch, 2**n_qubits),
            next_imag.permute(inverse).reshape(batch, 2**n_qubits))


def _cnot_inverse_permutation(
    n_qubits: int,
    control: int,
    target: int,
    device: torch.device,
) -> torch.Tensor:
    basis = torch.arange(2**n_qubits, device=device, dtype=torch.long)
    control_shift = n_qubits - 1 - control
    target_shift = n_qubits - 1 - target
    control_bit = (basis >> control_shift) & 1
    forward = basis ^ (control_bit << target_shift)
    inverse = torch.empty_like(forward)
    inverse[forward] = basis
    return inverse


def _apply_cnot(
    state: torch.Tensor,
    control: int,
    target: int,
    n_qubits: int,
) -> torch.Tensor:
    inverse = _cnot_inverse_permutation(
        n_qubits, control, target, state.device
    )
    return state.index_select(1, inverse)


def _observable_action(
    n_qubits: int,
    observable: Sequence[tuple[int, str]],
    complex_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return inverse basis mapping and phases for a Pauli string.

    The returned tensors satisfy ``(O psi)[j] = phase[j] * psi[inverse[j]]``.
    They are registered as buffers and move to CUDA with the module.
    """
    dimension = 2**n_qubits
    basis = torch.arange(dimension, dtype=torch.long)
    forward = basis.clone()
    phase_input = torch.ones(dimension, dtype=complex_dtype)

    for wire, label in observable:
        shift = n_qubits - 1 - wire
        bit = (basis >> shift) & 1
        if label == "X":
            forward = forward ^ (1 << shift)
        elif label == "Y":
            forward = forward ^ (1 << shift)
            phase_input = phase_input * torch.where(
                bit == 0,
                torch.tensor(1j, dtype=complex_dtype),
                torch.tensor(-1j, dtype=complex_dtype),
            )
        elif label == "Z":
            phase_input = phase_input * torch.where(
                bit == 0,
                torch.tensor(1.0, dtype=complex_dtype),
                torch.tensor(-1.0, dtype=complex_dtype),
            )
        else:
            raise ValueError(f"Unsupported Pauli label: {label}")

    inverse = torch.empty_like(forward)
    phase_output = torch.empty_like(phase_input)
    inverse[forward] = basis
    phase_output[forward] = phase_input
    return inverse, phase_output.real, phase_output.imag



def generate_pauli_specs(
    n_qubits: int,
    k: int,
    n_vertex: int,
) -> list[tuple[tuple[int, str], ...]]:
    """Match ``generate_pauli_obs_list`` from ``method/qnn.py`` exactly."""
    specs: list[tuple[tuple[int, str], ...]] = []
    positions = range(n_qubits)
    for label in ("Z", "Y", "X"):
        for combo in combinations(positions, k):
            specs.append(tuple((wire, label) for wire in combo))
            if len(specs) == n_vertex:
                return specs
    return specs


class TorchStatevectorLayer(nn.Module):
    """PyTorch implementation of the project's quantum circuit."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        observables: Iterable[Sequence[tuple[int, str]]],
        dtype: torch.dtype = torch.float64,
        data_reuploading: bool = False,
        reupload_layers: int | None = None,
    ) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ValueError("n_qubits must be positive.")
        if n_layers < 1:
            raise ValueError("n_layers must be positive.")

        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.observables = [tuple(obs) for obs in observables]
        _complex_dtype(dtype)  # Validate supported real precision.
        # Data re-uploading (Pérez-Salinas et al., 2020): quando ativado, o
        # AngleEmbedding é reaplicado ao longo do circuito, em vez de apenas uma
        # vez no início, aumentando o espectro de frequências acessível.
        #
        # DESACOPLAMENTO R/V: n_layers = nº TOTAL de blocos variacionais (V, o
        # "treino/profundidade"); reupload_layers = R = nº de reinjeções do dado
        # (a "profundidade de re-uploading"). As R codificações são distribuídas
        # ao longo das n_layers camadas. Casos:
        #   - data_reuploading=False  -> codifica 1x no início (baseline);
        #   - True e reupload_layers=None -> codifica antes de TODA camada
        #     (R = n_layers; comportamento anterior, retrocompatível);
        #   - True e reupload_layers=R -> R codificações espalhadas (R<=n_layers).
        self.data_reuploading = bool(data_reuploading)
        self.reupload_layers = reupload_layers
        if self.data_reuploading:
            R = int(reupload_layers) if reupload_layers else self.n_layers
            R = max(1, min(R, self.n_layers))
            self._encode_layers = {
                int(round(k * self.n_layers / R)) for k in range(R)
            }
        else:
            self._encode_layers = set()

        # Same shape used by qml.StronglyEntanglingLayers.
        self.weights = nn.Parameter(
            torch.empty(self.n_layers, self.n_qubits, 3, dtype=dtype)
        )
        nn.init.uniform_(self.weights, 0.0, 2.0 * math.pi)

        if self.n_qubits == 1:
            self.ranges = (0,) * self.n_layers
        else:
            self.ranges = tuple(
                (layer % (self.n_qubits - 1)) + 1
                for layer in range(self.n_layers)
            )

        # Cache all discrete circuit actions. Buffers follow the module when
        # ``.to("cuda")`` or ``.to("mps")`` is called and avoid rebuilding permutations on
        # every training epoch.
        self._cnot_names: list[list[str]] = []
        for layer, distance in enumerate(self.ranges):
            layer_names: list[str] = []
            if self.n_qubits > 1:
                for control in range(self.n_qubits):
                    target = (control + distance) % self.n_qubits
                    name = f"_cnot_inverse_{layer}_{control}"
                    permutation = _cnot_inverse_permutation(
                        self.n_qubits, control, target, torch.device("cpu")
                    )
                    self.register_buffer(name, permutation, persistent=False)
                    layer_names.append(name)
            self._cnot_names.append(layer_names)

        self._observable_buffer_names: list[tuple[str, str, str]] = []
        for index, observable in enumerate(self.observables):
            inverse, phase_real, phase_imag = _observable_action(
                self.n_qubits, observable, self.complex_dtype
            )
            inverse_name = f"_observable_inverse_{index}"
            real_name = f"_observable_phase_real_{index}"
            imag_name = f"_observable_phase_imag_{index}"
            self.register_buffer(inverse_name, inverse, persistent=False)
            self.register_buffer(real_name, phase_real, persistent=False)
            self.register_buffer(imag_name, phase_imag, persistent=False)
            self._observable_buffer_names.append(
                (inverse_name, real_name, imag_name)
            )

    @property
    def real_dtype(self):
        return self.weights.dtype

    @property
    def complex_dtype(self):
        return _complex_dtype(self.weights.dtype)

    def _forward_real_pair(self, angles: torch.Tensor) -> torch.Tensor:
        """Differentiable MPS backend using real and imaginary float32 states.

        No complex tensor is ever created on MPS. The unitary, parameters,
        entanglers, and measurements remain identical to the complex backend.
        """
        batch = angles.shape[0]
        sr = torch.zeros(batch, 2**self.n_qubits,
                         device=angles.device, dtype=angles.dtype)
        si = torch.zeros_like(sr)
        sr[:, 0] = 1.0

        def encode(sr: torch.Tensor, si: torch.Tensor):
            for wire in range(angles.shape[1]):
                gr, gi = _rx_real_pair(angles[:, wire])
                sr, si = _apply_single_gate_real_pair(
                    sr, si, gr, gi, wire, self.n_qubits)
            return sr, si

        if not self.data_reuploading:
            sr, si = encode(sr, si)

        for layer in range(self.n_layers):
            if layer in self._encode_layers:
                sr, si = encode(sr, si)
            for wire in range(self.n_qubits):
                phi, theta, omega = self.weights[layer, wire]
                gr, gi = _rot_real_pair(phi, theta, omega)
                sr, si = _apply_single_gate_real_pair(
                    sr, si, gr, gi, wire, self.n_qubits)
            if self.n_qubits > 1:
                for name in self._cnot_names[layer]:
                    indices = getattr(self, name)
                    sr = sr.index_select(1, indices)
                    si = si.index_select(1, indices)

        expectations = []
        for inv_name, real_name, imag_name in self._observable_buffer_names:
            inv = getattr(self, inv_name)
            pr = getattr(self, real_name)
            pi = getattr(self, imag_name)
            xr, xi = sr.index_select(1, inv), si.index_select(1, inv)
            # Real part of <psi| O |psi>, with phase = pr + i*pi.
            tr = pr * xr - pi * xi
            ti = pr * xi + pi * xr
            expectations.append(torch.sum(sr * tr + si * ti, dim=1))
        return torch.stack(expectations, dim=1)

    def _encode(self, state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        """qml.AngleEmbedding(...): default rotation is RX and only the first
        ``len(features)`` wires are used."""
        for wire in range(angles.shape[1]):
            state = _apply_single_qubit_gate(
                state,
                _rx(angles[:, wire], self.complex_dtype),
                wire,
                self.n_qubits,
            )
        return state

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        if angles.ndim == 1:
            angles = angles.unsqueeze(0)
        if angles.ndim != 2:
            raise ValueError("angles must have shape (batch, features).")
        if angles.shape[1] > self.n_qubits:
            raise ValueError("AngleEmbedding accepts at most n_qubits features.")
        if angles.device != self.weights.device or angles.dtype != self.weights.dtype:
            raise ValueError('Quantum inputs must match weights device and dtype: '
                             f'inputs={angles.device}/{angles.dtype}, '
                             f'weights={self.weights.device}/{self.weights.dtype}')

        if angles.device.type == 'mps':
            return self._forward_real_pair(angles)

        batch = angles.shape[0]
        state = torch.zeros(
            batch,
            2**self.n_qubits,
            device=angles.device,
            dtype=self.complex_dtype,
        )
        state[:, 0] = 1.0

        # Sem re-uploading: codifica a entrada apenas uma vez no início.
        if not self.data_reuploading:
            state = self._encode(state, angles)

        # qml.StronglyEntanglingLayers with default CNOT imprimitive/ranges.
        for layer in range(self.n_layers):
            # Com re-uploading: recodifica a entrada nas posições agendadas
            # (R codificações distribuídas ao longo das n_layers camadas).
            if layer in self._encode_layers:
                state = self._encode(state, angles)
            for wire in range(self.n_qubits):
                phi, theta, omega = self.weights[layer, wire]
                state = _apply_single_qubit_gate(
                    state,
                    _rot(phi, theta, omega, self.complex_dtype),
                    wire,
                    self.n_qubits,
                )

            if self.n_qubits > 1:
                for name in self._cnot_names[layer]:
                    state = state.index_select(1, getattr(self, name))

        expectations = []
        for inverse_name, real_name, imag_name in self._observable_buffer_names:
            phase = torch.complex(
                getattr(self, real_name), getattr(self, imag_name)
            )
            transformed = (
                state.index_select(1, getattr(self, inverse_name)) * phase
            )
            expectations.append(
                torch.sum(state.conj() * transformed, dim=1).real
            )
        return torch.stack(expectations, dim=1)


class TorchQuantumNeuralNetwork(nn.Module):
    """Drop-in state-vector counterpart of ``QuantumNeuralNetwork``."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        output_dim: int = 1,
        circuit_type: str = "strong",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        data_reuploading: bool = False,
        reupload_layers: int | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        if circuit_type != "strong":
            raise NotImplementedError(
                "The test backend currently targets the project's strong ansatz."
            )
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.n_output = self.n_qubits
        self.output_dim = int(output_dim)
        self._dtype = dtype
        self._torch_device = pick_torch_device(device)
        observables = [((wire, "Z"),) for wire in range(self.n_qubits)]
        self.q_layer = TorchStatevectorLayer(
            self.n_qubits, self.n_layers, observables, dtype=dtype,
            data_reuploading=data_reuploading, reupload_layers=reupload_layers,
        )
        self.to(self._torch_device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_layer(torch.pi * torch.tanh(x))


class TorchCorrelatorQuantumNeuralNetwork(nn.Module):
    """Drop-in state-vector counterpart of the project's CQNN."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        k: int = 2,
        n_vertex: int = 9,
        nonlinear: bool | None = None,
        circuit_type: str = "strong",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        data_reuploading: bool = False,
        reupload_layers: int | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        if circuit_type != "strong":
            raise NotImplementedError(
                "The test backend currently targets the project's strong ansatz."
            )
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.k = int(k)
        self.n_vertex = int(n_vertex)
        self.n_output = self.n_vertex
        self.alpha = 1.5 * self.n_qubits
        self.nonlinear = nn.Tanh() if nonlinear else None
        self._dtype = dtype
        self._torch_device = pick_torch_device(device)

        specs = generate_pauli_specs(
            self.n_qubits, self.k, self.n_vertex
        )
        if len(specs) != self.n_vertex:
            raise ValueError(
                f"n_vertex={self.n_vertex} exceeds the available correlators."
            )
        self.q_layer = TorchStatevectorLayer(
            self.n_qubits, self.n_layers, specs, dtype=dtype,
            data_reuploading=data_reuploading, reupload_layers=reupload_layers,
        )
        self.to(self._torch_device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.q_layer(torch.pi * torch.tanh(x))
        if self.nonlinear is not None:
            output = self.nonlinear(self.alpha * output)
        return output
