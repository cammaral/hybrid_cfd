"""Steady cylinder PINN, built from the ORIGINAL BSE MLP/HybridCQN/TorchQNN."""
from __future__ import annotations
import torch
from torch import nn
from .nn import MLP, Sine
from .hnn import HybridCQN
from .torch_qnn import TorchQuantumNeuralNetwork
from .entanglement import configure_topology
from utils.device import pick_torch_device

_ACT = {
    'tanh': nn.Tanh,
    'sigmoid': nn.Sigmoid,
    'silu': nn.SiLU,
    'gelu': nn.GELU,
    'softplus': nn.Softplus,
    'mish': nn.Mish,
    'sine': Sine,
}


class FlowNet(nn.Module):
    """Outputs u, v and OpenFOAM *kinematic* pressure, in physical units.

    Normalized network input: 2*x/L-1, 2*y/H-1, 2*(Re-Re_min)/(Re_max-Re_min)-1.
    Output scales: U_mean, U_mean, U_mean**2. Autograd handles chain rule.
    """

    def __init__(self, config: dict, device: torch.device, dtype: torch.dtype):
        super().__init__()
        m = config['model']
        problem = config['problem']
        g = problem['geometry']
        # Resolve once and pass the selected backend to all nested modules.
        device = pick_torch_device(device)
        self._torch_device = device
        self.method = m['method'].upper()
        self.geometry = g
        self.re_range = problem['reynolds']['range']
        self.hard_solid_bc = m.get('hard_solid_bc', False)
        if type(self.hard_solid_bc) is not bool:
            raise ValueError('hard_solid_bc must be a boolean')
        self.input_normalization = m.get('input_normalization','minmax')
        if self.input_normalization not in ('minmax','diameter','height'):
            raise ValueError('input_normalization must be minmax, diameter or height')
        act = _ACT[m.get('activation', 'tanh').lower()]()
        width = int(m['hidden'])
        blocks = int(m['base_blocks'])
        if self.method == 'MLP':
            self.model = MLP(
                hidden=width, blocks=blocks, activation=act,
                output=3, input_dim=3, device=str(device), dtype=dtype
            )
            self.ranges = None
            self.entanglement_edges = None
        elif self.method == 'HSWAP':
            if m.get('topology', 'pre') != 'pre':
                raise ValueError('This controlled study fixes HSWAP topology=pre')
            if m.get('circuit_type', 'strong') != 'strong':
                raise ValueError('This project uses the original strong Rot/CNOT only')
            if m.get('data_reuploading', False):
                raise ValueError('Disable reuploading for the scrambling-controlled study')
            nq = int(m['n_qubits']); nl = int(m['n_layers'])
            # Same C->Q->Output definition as method/hnn.py from BSE.
            pre = MLP(
                hidden=width, blocks=blocks, activation=act,
                output=nq, input_dim=3, device=str(device), dtype=dtype
            )
            qnn = TorchQuantumNeuralNetwork(
                n_qubits=nq, n_layers=nl, circuit_type='strong',
                device=device, dtype=dtype,
                data_reuploading=False,
            )
            self.entanglement_edges = configure_topology(qnn, m.get('range_pattern', 'original'))
            self.ranges = list(qnn.q_layer.ranges) if m.get('range_pattern', 'original') == 'original' else None
            self.model = HybridCQN(
                classical_pre=pre,
                qnn_block=qnn,
                classical_post=None,
                input_dim=3, output_dim=3,
                device=str(device), dtype=dtype,
                freeze_quantum=bool(m.get('freeze_quantum', False)),
            )
        else:
            raise ValueError('method must be MLP or HSWAP')
        self.to(device=device, dtype=dtype)

    @property
    def quantum_layer(self):
        if self.method != 'HSWAP':
            return None
        return self.model.qnn.q_layer

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        g = self.geometry
        lo, hi = self.re_range
        if self.input_normalization=='diameter':
            x=(points[:,0]-g['center_x'])/g['diameter']
            y=(points[:,1]-g['center_y'])/g['diameter']
        elif self.input_normalization=='height':
            x=(points[:,0]-g['length']/2)/g['height']
            y=(points[:,1]-g['height']/2)/g['height']
        else:
            x=2.0*points[:,0]/g['length']-1.0
            y=2.0*points[:,1]/g['height']-1.0
        inp = torch.stack((x,y,
            2.0 * (points[:, 2] - lo) / (hi - lo) - 1.0,
        ), dim=-1)
        pred = self.model(inp)
        U = g['mean_velocity']
        if self.hard_solid_bc:
            # Smooth dimensionless factors: zero on both walls and the cylinder.
            # No sqrt/clamping: derivatives required by Navier–Stokes stay smooth.
            # Shared output transform for classical and hybrid models; pressure
            # and the soft inlet/outlet conditions retain their original meaning.
            yy = points[:, 1]
            wall = 4.0 * yy * (g['height'] - yy) / g['height']**2
            radius2 = (g['diameter'] / 2.0)**2
            r2 = (points[:, 0] - g['center_x'])**2 + (yy - g['center_y'])**2
            mask = wall * (r2 - radius2) / (r2 + radius2)
            pred = torch.stack((mask * pred[:, 0], mask * pred[:, 1], pred[:, 2]), dim=-1)
        return torch.stack((U * pred[:, 0], U * pred[:, 1], U**2 * pred[:, 2]), dim=-1)
