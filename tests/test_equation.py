import unittest
import torch
from torch import nn
from equation.cylinder import Cylinder, ScaledModel


class TestEquation(unittest.TestCase):
    def test_scales_and_chain_rule(self):
        p = Cylinder()
        self.assertAlmostEqual(p.viscosity, .001)
        self.assertAlmostEqual(Cylinder(reynolds=100).viscosity, .0002)
        self.assertAlmostEqual(p.inlet(torch.tensor(p.height/2)).item(), .3, places=6)
        raw = nn.Linear(2, 3, bias=False).double()
        with torch.no_grad(): raw.weight.fill_(1)
        model = ScaledModel(raw, p)
        x = torch.tensor([[p.length/2, p.height/2]], dtype=torch.float64, requires_grad=True)
        torch.testing.assert_close(model(x), torch.zeros(1,3,dtype=torch.float64))
        grad = torch.autograd.grad(model(x)[0,0], x)[0]
        torch.testing.assert_close(grad, torch.tensor([[2*.2/2.2, 2*.2/.41]],dtype=torch.float64))
        self.assertEqual(ScaledModel(nn.Linear(3,3).double(), Cylinder(mode="transient"))(torch.ones(2,3,dtype=torch.float64)).shape,(2,3))
        with self.assertRaises(ValueError): Cylinder(diameter=2)
