"""Check the MPS real/imaginary backend against the original complex math.

Runs on CPU so correctness is checked even without an Apple GPU.
"""
import torch
from method.torch_qnn import TorchStatevectorLayer


def test_real_pair_matches_complex_outputs_and_derivatives():
    for reupload in (False, True):
        torch.manual_seed(123)
        layer = TorchStatevectorLayer(
            n_qubits=3, n_layers=2,
            observables=[((0, 'Z'),), ((1, 'X'),), ((2, 'Y'),),
                         ((0, 'X'), (2, 'Y'))],
            dtype=torch.float64,
            data_reuploading=reupload,
        )
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        a = layer(x)
        b = layer._forward_real_pair(x)
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        ga, wa = torch.autograd.grad(a.square().sum(), (x, layer.weights),
                                    create_graph=True, retain_graph=True)
        gb, wb = torch.autograd.grad(b.square().sum(), (x, layer.weights),
                                    create_graph=True, retain_graph=True)
        torch.testing.assert_close(ga, gb, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(wa, wb, atol=1e-11, rtol=1e-11)
        dda = torch.autograd.grad(ga.square().sum(), x, retain_graph=True)[0]
        ddb = torch.autograd.grad(gb.square().sum(), x)[0]
        torch.testing.assert_close(dda, ddb, atol=1e-10, rtol=1e-10)


def test_real_pair_navier_stokes_second_derivative_cpu():
    """Run full second-derivative PDE and backward through the MPS code path on CPU."""
    import types
    from utils.config import load
    from method.flow import FlowNet
    from equation.navier_stokes import residual

    cfg = load()
    cfg['model'].update(method='HSWAP', n_qubits=3, n_layers=2,
                        hidden=6, base_blocks=2, range_pattern='original')
    net = FlowNet(cfg, torch.device('cpu'), torch.float32)
    layer = net.quantum_layer
    layer.forward = types.MethodType(
        lambda self, angles: self._forward_real_pair(angles), layer
    )
    points = torch.tensor([[0.6, 0.2, 20.0]], dtype=torch.float32)
    loss = residual(net, points, cfg['problem']['geometry']).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert layer.weights.grad is not None
    assert torch.isfinite(layer.weights.grad).all()
