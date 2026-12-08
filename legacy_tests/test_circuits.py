import unittest

import pennylane as qml
import torch

from method.quantum.circuits import QuantumCircuit


class TestCircuits(unittest.TestCase):
    def test_shapes_and_reuploading(self):
        for kind in ("basic", "strong", "hea"):
            for reuploading in (False, True):
                for qubits in (1, 2, 3):
                    with self.subTest(kind=kind, reuploading=reuploading, qubits=qubits):
                        model = QuantumCircuit(qubits, 3, kind, reuploading).double()
                        x = torch.full((2, qubits), 0.2, dtype=torch.float64)
                        y = model(x)
                        self.assertEqual(y.shape, (2, qubits))
                        self.assertTrue((y.abs() <= 1 + 1e-10).all())
                        self.assertEqual(model(x[0]).shape, (qubits,))
                        tape = qml.workflow.construct_tape(model.circuit)(x, model.weights)
                        count = sum(op.name == "AngleEmbedding" for op in tape.operations)
                        self.assertEqual(count, 3 if reuploading else 1)
                # Resultado analítico: sem pesos, um qubit sofre somente RX.
                model = QuantumCircuit(1, 3, kind, reuploading).double()
                with torch.no_grad():
                    model.weights.zero_()
                x = torch.tensor([[0.2]], dtype=torch.float64)
                expected = torch.cos(torch.pi * torch.tanh(x) * (3 if reuploading else 1))
                torch.testing.assert_close(model(x), expected)

    def test_basic_and_strong_match_reference_templates(self):
        for kind in ("basic", "strong"):
            model = QuantumCircuit(3, 3, kind).double()

            @qml.qnode(qml.device("default.qubit", wires=3), interface="torch", diff_method="backprop")
            def reference(x, weights):
                qml.AngleEmbedding(torch.pi * torch.tanh(x), wires=range(3))
                template = qml.BasicEntanglerLayers if kind == "basic" else qml.StronglyEntanglingLayers
                template(weights, wires=range(3))
                return tuple(qml.expval(qml.PauliZ(i)) for i in range(3))

            x = torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float64)
            torch.testing.assert_close(model(x), torch.stack(reference(x, model.weights), dim=-1))

    def test_pinn_derivatives_and_training(self):
        for kind in ("basic", "strong", "hea"):
            for reuploading in (False, True):
                with self.subTest(kind=kind, reuploading=reuploading):
                    torch.manual_seed(42)
                    model = QuantumCircuit(2, 2, kind, reuploading).double()
                    x = torch.tensor([[0.1, -0.2]], dtype=torch.float64, requires_grad=True)
                    self.assertTrue(torch.autograd.gradcheck(model, (x,)))
                    self.assertTrue(torch.autograd.gradgradcheck(model, (x,)))
                    first = torch.autograd.grad(model(x).sum(), x, create_graph=True)[0]
                    second = torch.autograd.grad(first[:, 0].sum(), x, create_graph=True)[0]
                    loss = second.square().mean()
                    loss.backward()
                    self.assertTrue(torch.isfinite(model.weights.grad).all())
                    self.assertGreater(model.weights.grad.abs().sum().item(), 0)
                    before = model.weights.detach().clone()
                    torch.optim.Adam(model.parameters(), lr=0.001).step()
                    self.assertFalse(torch.equal(before, model.weights))


if __name__ == "__main__":
    unittest.main()
