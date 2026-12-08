import unittest

import torch

from method.classical.mlp import MLP


class TestMLP(unittest.TestCase):
    def test_stationary_and_transient(self):
        for input_dim in (2, 3):
            model = MLP(hidden=8, blocks=2, input_dim=input_dim).double()
            prediction = model(torch.randn(7, input_dim, dtype=torch.float64))
            self.assertEqual(prediction.shape, (7, 3))
            self.assertEqual(prediction.dtype, torch.float64)
            self.assertTrue(torch.isfinite(prediction).all())

    def test_input_derivatives(self):
        torch.manual_seed(42)
        model = MLP(hidden=4, blocks=2, input_dim=3).double()
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(model, (x,)))
        self.assertTrue(torch.autograd.gradgradcheck(model, (x,)))

    def test_training_through_second_derivatives(self):
        torch.manual_seed(42)
        model = MLP(hidden=8, blocks=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        x = torch.randn(6, 2, requires_grad=True)
        prediction = model(x)
        u = prediction[:, 0]
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        dxx = torch.autograd.grad(du[:, 0].sum(), x, create_graph=True)[0][:, 0]
        dyy = torch.autograd.grad(du[:, 1].sum(), x, create_graph=True)[0][:, 1]
        loss = (dxx + dyy).square().mean() + prediction.square().mean()
        before = model.hidden_layers[0].weight.detach().clone()
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.hidden_layers[0].weight))


if __name__ == "__main__":
    unittest.main()
