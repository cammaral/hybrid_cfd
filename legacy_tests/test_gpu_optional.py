"""These tests run on real MPS/CUDA only; never fake GPU support."""
import pytest
import torch
from utils.config import load
from method.flow import FlowNet
from equation.navier_stokes import residual

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA hardware unavailable')
def test_cuda_navier_stokes_second_derivative():
    _run(torch.device('cuda'))

@pytest.mark.skipif(not (hasattr(torch.backends,'mps') and torch.backends.mps.is_available()),
                    reason='MPS hardware unavailable')
def test_mps_navier_stokes_second_derivative():
    _run(torch.device('mps'))

def _run(device):
    cfg=load();cfg['model'].update(n_qubits=3, range_pattern='original',n_layers=2,hidden=6,base_blocks=2)
    net=FlowNet(cfg,device,torch.float32)
    xx=torch.tensor([[.6,.2,20.0]],dtype=torch.float32,device=device)
    loss=residual(net,xx,cfg['problem']['geometry']).square().mean()
    loss.backward()
    assert bool(torch.isfinite(loss).item())
    assert net.quantum_layer.weights.grad is not None
    assert bool(torch.isfinite(net.quantum_layer.weights.grad).all().item())
