"""Circuitos diferenciáveis em PennyLane, com interface PyTorch."""

import pennylane as qml
import torch
from torch import nn


class QuantumCircuit(nn.Module):
    """Bloco quântico: features → expectativas de Z, uma por qubit.

    Encoding RX(pi*tanh(x)), como na referência. Com reuploading=True,
    repete esse encoding antes de cada camada variacional quântica.

    basic: RX + anel CNOT (template BasicEntanglerLayers).
    strong: Rot + CNOT com alcance variável (StronglyEntanglingLayers).
    hea: RY e RZ por qubit + cadeia CNOT de vizinhos, sem fechar o anel.

    Simulação analítica, sem shots. Este bloco não é ainda uma PINN completa:
    sua saída está em [-1, 1], não representa diretamente u, v e p físicos.
    """

    def __init__(self, n_qubits=4, n_layers=2, circuit_type="strong", reuploading=False):
        super().__init__()
        if type(n_qubits) is not int or type(n_layers) is not int or min(n_qubits, n_layers) < 1:
            raise ValueError("n_qubits e n_layers devem ser inteiros positivos.")
        if circuit_type not in ("basic", "strong", "hea"):
            raise ValueError("circuit_type deve ser basic, strong ou hea.")
        if type(reuploading) is not bool:
            raise ValueError("reuploading deve ser True ou False.")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_output = n_qubits
        self.circuit_type = circuit_type
        self.reuploading = reuploading
        shape = (n_layers, n_qubits)
        if circuit_type != "basic":
            shape += (3 if circuit_type == "strong" else 2,)
        self.weights = nn.Parameter(torch.empty(shape).uniform_(0, 2 * torch.pi))
        wires = range(n_qubits)
        device = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(angles, weights):
            for layer in range(n_layers):
                if layer == 0 or reuploading:
                    qml.AngleEmbedding(angles, wires=wires, rotation="X")
                if circuit_type == "basic":
                    qml.BasicEntanglerLayers(weights[layer:layer + 1], wires=wires)
                elif circuit_type == "strong":
                    ranges = [(layer % (n_qubits - 1)) + 1] if n_qubits > 1 else None
                    qml.StronglyEntanglingLayers(weights[layer:layer + 1], wires=wires, ranges=ranges)
                else:
                    for wire in wires:
                        qml.RY(weights[layer, wire, 0], wires=wire)
                        qml.RZ(weights[layer, wire, 1], wires=wire)
                    for wire in range(n_qubits - 1):
                        qml.CNOT(wires=[wire, wire + 1])
            return tuple(qml.expval(qml.PauliZ(wire)) for wire in wires)

        self.circuit = circuit

    def forward(self, x):
        if x.ndim not in (1, 2) or not 1 <= x.shape[-1] <= self.n_qubits:
            raise ValueError("Entrada: (features,) ou (batch, features), com 1 <= features <= n_qubits.")
        angles = torch.pi * torch.tanh(x)
        return torch.stack(self.circuit(angles, self.weights), dim=-1).to(dtype=x.dtype)
