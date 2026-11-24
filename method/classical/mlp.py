"""MLP para PINN: (x, y) ou (x, y, t) → (u, v, p)."""

from torch import nn


class MLP(nn.Module):
    """blocks é o número de camadas ocultas; hidden é a largura de cada uma.

    Mantém a estrutura da MLP de referência, com Tanh por padrão e saída linear.
    Dispositivo e precisão são definidos com model.to(...), como no PyTorch.
    """

    def __init__(self, hidden=64, blocks=3, activation=None, output=3, input_dim=2):
        super().__init__()
        if min(hidden, blocks, output, input_dim) < 1:
            raise ValueError("As dimensões e o número de camadas devem ser positivos.")

        self.hidden_layers = nn.ModuleList([nn.Linear(input_dim, hidden)])
        self.hidden_layers.extend(nn.Linear(hidden, hidden) for _ in range(blocks - 1))
        self.output_layer = nn.Linear(hidden, output)
        self.activation = nn.Tanh() if activation is None else activation

    def forward(self, x):
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
        return self.output_layer(x)
