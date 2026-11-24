"""Composição MLP–circuito seguindo as topologias HSWAP da referência."""

from torch import nn

from method.classical.mlp import MLP
from method.quantum.circuits import QuantumCircuit


class HybridPINN(nn.Module):
    """Recebe (x,y) ou (x,y,t) e retorna (u,v,p), com saída linear.

    pre:  MLP → circuito → saída linear.
    post: projeção linear → circuito → MLP.
    both: MLP → circuito → MLP.

    base_blocks segue a referência: um slot quântico e base_blocks-1
    camadas ocultas clássicas. Em both, divide essas camadas entre os lados.
    Mantém hidden em todas as posições e uma feature por qubit.

    O reuploading recodifica as MESMAS features clássicas antes de cada
    camada variacional quântica. A MLP anterior é calculada uma vez.
    """

    def __init__(self, hidden=64, base_blocks=3, input_dim=2, output=3,
                 topology="pre", n_qubits=4, n_layers=2, circuit_type="strong",
                 reuploading=False, activation=None, freeze_quantum=False):
        super().__init__()
        if topology not in ("pre", "post", "both"):
            raise ValueError("topology deve ser pre, post ou both.")
        if type(base_blocks) is not int or base_blocks < 2:
            raise ValueError("base_blocks deve ser inteiro >= 2.")
        if topology == "both" and base_blocks < 3:
            raise ValueError("topology=both requer base_blocks >= 3.")
        self.topology = topology
        classical_layers = base_blocks - 1
        pre_layers = (classical_layers if topology == "pre" else
                      classical_layers // 2 if topology == "both" else 0)
        post_layers = classical_layers - pre_layers

        # Sem MLP anterior, projeta as coordenadas para uma feature por qubit.
        # Quando há MLP, sua saída já tem n_qubits: não insere outro adaptador.
        self.pre = (MLP(hidden=hidden, blocks=pre_layers, activation=activation,
                        input_dim=input_dim, output=n_qubits) if pre_layers else
                    nn.Linear(input_dim, n_qubits))
        self.qnn = QuantumCircuit(n_qubits=n_qubits, n_layers=n_layers,
                                  circuit_type=circuit_type, reuploading=reuploading)
        self.post = (MLP(hidden=hidden, blocks=post_layers, activation=activation,
                         input_dim=n_qubits, output=output) if post_layers else
                     nn.Linear(n_qubits, output))
        # Congelar pesos não interrompe as derivadas das features clássicas.
        self.qnn.requires_grad_(not freeze_quantum)

    def forward(self, x):
        features = self.pre(x)
        return self.post(self.qnn(features))
