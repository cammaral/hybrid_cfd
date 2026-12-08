"""Actual device tests. Do not silently fall back to CPU.

The classical PINN and state-vector tests run on every available backend,
including the real/imaginary simulation on MPS. Only absent hardware is skipped.
"""
import pytest
import torch
from utils.config import load
from method.flow import FlowNet
from equation.navier_stokes import residual
from utils.device import pick_torch_device


def _run(device, method):
    cfg = load()
    cfg['model'].update(method=method,n_qubits=3,range_pattern='original',
                        n_layers=2,hidden=6,base_blocks=2)
    net=FlowNet(cfg,device,torch.float32)
    xx=torch.tensor([[.6,.2,20.0]],dtype=torch.float32,device=device)
    loss=residual(net,xx,cfg['problem']['geometry']).square().mean()
    loss.backward()
    assert next(net.parameters()).device.type == device.type
    assert torch.isfinite(loss).item()
    if method == 'HSWAP':
        assert net.quantum_layer.weights.grad is not None
        assert torch.isfinite(net.quantum_layer.weights.grad).all().item()


def test_classical_cpu():
    _run(torch.device('cpu'),'MLP')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='No CUDA hardware')
def test_classical_cuda():
    _run(torch.device('cuda'),'MLP')


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='No MPS hardware')
def test_classical_mps():
    _run(torch.device('mps'),'MLP')


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='No MPS hardware')
def test_hybrid_mps():
    _run(torch.device('mps'), 'HSWAP')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='No CUDA hardware')
def test_hybrid_cuda():
    _run(torch.device('cuda'),'HSWAP')


def test_select_cpu_and_explicit_unavailable_backend():
    assert pick_torch_device('cpu').type == 'cpu'
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match='unavailable'):
            pick_torch_device('cuda')
    if not torch.backends.mps.is_available():
        with pytest.raises(RuntimeError, match='unavailable'):
            pick_torch_device('mps')
