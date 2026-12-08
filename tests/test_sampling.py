import unittest
import numpy as np
import torch
from data.sampling import sample_points
from equation.cylinder import Cylinder

COUNTS = dict(interior=64, inlet=12, walls=12, cylinder=16, outlet=12, initial=24)

class TestSampling(unittest.TestCase):
    def test_geometry_time_and_repeatability(self):
        for mode in ("steady", "transient"):
            p=Cylinder(mode=mode);a=sample_points(p,COUNTS,42);b=sample_points(p,COUNTS,42)
            for name,x in a.items():
                torch.testing.assert_close(x,b[name]);self.assertEqual(x.shape,(COUNTS[name],p.input_dim))
                self.assertEqual(x.requires_grad,name in ('interior','outlet'))
                if mode=='transient':self.assertTrue(((x[:,2]>=0)&(x[:,2]<=p.end_time)).all())
            self.assertEqual(int((a['walls'][:,1]==0).sum()),6)
            self.assertEqual(int((a['walls'][:,1]>0).sum()),6)
            xy=a['interior'].detach().numpy()[:,:2]
            self.assertTrue((((xy-[p.center_x,p.center_y])**2).sum(1)>(p.diameter/2)**2).all())
            radius=torch.linalg.vector_norm(a['cylinder'][:,:2]-torch.tensor([p.center_x,p.center_y]),dim=1)
            torch.testing.assert_close(radius,torch.full_like(radius,p.diameter/2))
            if mode=='transient':self.assertTrue((a['initial'][:,2]==0).all())
        with self.assertRaises(ValueError):sample_points(Cylinder(),{**COUNTS,'interior':0},42)
