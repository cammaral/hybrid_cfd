import unittest
import torch
from torch import nn
from equation.cylinder import Cylinder
from equation.navier_stokes import residuals


class TestPhysics(unittest.TestCase):
    def test_poiseuille_and_transient_acceleration(self):
        p = Cylinder(density=3)
        class Poiseuille(nn.Module):
            def forward(self, x):
                u = p.inlet(x[:,1]); pressure = -12*p.density*p.viscosity*p.mean_velocity*x[:,0]/p.height**2
                return torch.stack([u,x[:,0]*0,pressure],1)
        x = torch.rand(8,2,dtype=torch.float64,requires_grad=True)
        torch.testing.assert_close(residuals(Poiseuille(),x,p),torch.zeros_like(x[:, :1]).expand(-1,3),atol=1e-12,rtol=0)
        p = Cylinder(mode="transient",density=3)
        class Accelerating(nn.Module):
            def forward(self,x): return torch.stack([x[:,2],x[:,0]*0,-p.density*x[:,0]],1)
        x = torch.rand(8,3,dtype=torch.float64,requires_grad=True)
        torch.testing.assert_close(residuals(Accelerating(),x,p),torch.zeros_like(x),atol=1e-12,rtol=0)

    def test_nonzero_residual(self):
        class Polynomial(nn.Module):
            def forward(self,x): return torch.stack([x[:,0]**2,x[:,1]**2,x[:,0]+2*x[:,1]],1)
        p=Cylinder();x=torch.rand(4,2,dtype=torch.float64,requires_grad=True)
        u,v=x[:,0],x[:,1];scale=p.mean_velocity**2/p.diameter
        expected=torch.stack([(2*u**3+1/p.density-2*p.viscosity)/scale,
                              (2*v**3+2/p.density-2*p.viscosity)/scale,
                              (2*u+2*v)*p.diameter/p.mean_velocity],1)
        torch.testing.assert_close(residuals(Polynomial(),x,p),expected)
