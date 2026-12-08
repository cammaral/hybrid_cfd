import unittest

import pennylane as qml
import torch
from torch import nn

from method.classical.mlp import MLP
from method.hybrid.hnn import HybridPINN


class TestHybrid(unittest.TestCase):
    def test_topologies_and_classical_features(self):
        for topology in ("pre", "post", "both"):
            model = HybridPINN(hidden=5, base_blocks=5, input_dim=3,
                               topology=topology, n_qubits=2, n_layers=3,
                               reuploading=True).double()
            x = torch.randn(2, 3, dtype=torch.float64)
            y = model(x)
            self.assertEqual(y.shape, (2, 3))
            self.assertEqual(sum(len(m.hidden_layers) for m in (model.pre, model.post)
                                 if isinstance(m, MLP)), 4)
            self.assertIsInstance(model.pre, nn.Linear if topology == "post" else MLP)
            self.assertIsInstance(model.post, nn.Linear if topology == "pre" else MLP)
            # Todas as recodificações recebem features clássicas, não x cru
            # nem medições intermediárias do circuito.
            features = model.pre(x)
            angles = torch.pi * torch.tanh(features)
            tape = qml.workflow.construct_tape(model.qnn.circuit)(angles, model.qnn.weights)
            encodings = [op for op in tape.operations if op.name == "AngleEmbedding"]
            self.assertEqual(len(encodings), 3)
            for encoding in encodings:
                torch.testing.assert_close(encoding.parameters[0], angles)
            torch.testing.assert_close(y, model.post(model.qnn(features)))

    def test_pinn_gradients_for_all_combinations(self):
        for topology in ("pre", "post", "both"):
            for kind in ("basic", "strong", "hea"):
                for reuploading in (False, True):
                    with self.subTest(topology=topology, kind=kind, reuploading=reuploading):
                        torch.manual_seed(42)
                        model = HybridPINN(hidden=4, topology=topology, n_qubits=2,
                                           circuit_type=kind, reuploading=reuploading).double()
                        x = torch.tensor([[0.1, -0.2]], dtype=torch.float64, requires_grad=True)
                        self.assertTrue(torch.autograd.gradcheck(model, (x,)))
                        self.assertTrue(torch.autograd.gradgradcheck(model, (x,)))
                        pred = model(x)
                        du = torch.autograd.grad(pred[:, 0].sum(), x, create_graph=True)[0]
                        dxx = torch.autograd.grad(du[:, 0].sum(), x, create_graph=True)[0][:, 0]
                        loss = dxx.square().mean() + pred.square().mean()
                        loss.backward()
                        for parameter in model.parameters():
                            self.assertIsNotNone(parameter.grad)
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(model.qnn.weights.grad.abs().sum().item(), 0)
                        before = model.qnn.weights.detach().clone()
                        torch.optim.Adam(model.parameters(), lr=0.001).step()
                        self.assertFalse(torch.equal(before, model.qnn.weights))

    def test_freezing_keeps_classical_gradients(self):
        model = HybridPINN(hidden=4, topology="both", n_qubits=2,
                           reuploading=True, freeze_quantum=True).double()
        x = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
        y = model(x)
        dx = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        (dx.square().mean() + y.square().mean()).backward()
        self.assertIsNone(model.qnn.weights.grad)
        self.assertGreater(model.pre.hidden_layers[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.post.output_layer.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
