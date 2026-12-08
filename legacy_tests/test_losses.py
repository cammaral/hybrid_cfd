import unittest
import torch
from data.sampling import sample_points
from equation.cylinder import Cylinder,ScaledModel
from method.classical.mlp import MLP
from optimize.losses import LOSS_NAMES,compute_loss

class TestLosses(unittest.TestCase):
    def test_terms_scaling_and_backward(self):
        counts=dict(interior=12,inlet=6,walls=6,cylinder=6,outlet=6,initial=6)
        weights=dict.fromkeys(LOSS_NAMES,1.)
        for mode in ('steady','transient'):
            p=Cylinder(mode=mode,density=3)
            model=ScaledModel(MLP(hidden=4,blocks=2,input_dim=p.input_dim),p)
            points=sample_points(p,counts,42)
            x=points['inlet'].detach();target=model(x).detach().clone()
            target[:,2]+=p.density*p.mean_velocity**2
            total,terms=compute_loss(model,p,points,dict(x=x,y=target),weights)
            self.assertEqual(set(terms),set(LOSS_NAMES))
            torch.testing.assert_close(terms['data_p'],torch.tensor(1.))
            torch.testing.assert_close(terms['data_u'],torch.tensor(0.))
            torch.testing.assert_close(total,sum(terms.values()))
            total.backward()
            self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()))
            _,pure=compute_loss(model,p,points,None,weights)
            self.assertEqual(pure['data_u'].item(),0)
            self.assertEqual(pure['data_p'].item(),0)
