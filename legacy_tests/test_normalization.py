import unittest
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
import yaml
from equation.cylinder import Cylinder, ScaledModel
from optimize.trainer import build_model, training_identity, validate_config

class TestNormalization(unittest.TestCase):
    def test_transform_and_derivatives(self):
        for mode in ('steady', 'transient'):
            p = Cylinder(mode=mode)
            for norm, center, scale in (
                ('minmax', [p.length/2, p.height/2], [p.length/2, p.height/2]),
                ('diameter', [p.center_x, p.center_y], [p.diameter]*2),
                ('height', [p.length/2, p.height/2], [p.height]*2),
            ):
                if mode == 'transient':
                    center += [p.end_time/2]; scale += [p.end_time/2]
                raw = nn.Linear(p.input_dim, 3, bias=False).double()
                with torch.no_grad(): raw.weight.fill_(1)
                model = ScaledModel(raw, p, norm)
                x = torch.tensor([center], dtype=torch.float64, requires_grad=True)
                torch.testing.assert_close(model(x), torch.zeros(1,3,dtype=torch.float64))
                expected = p.mean_velocity / torch.tensor([scale], dtype=torch.float64)
                torch.testing.assert_close(torch.autograd.grad(model(x)[0,0],x)[0],expected)

    def test_legacy_identity_and_state(self):
        c = yaml.safe_load(Path('configs/pinn.yaml').read_text())
        c['training']['seed'] = 42
        c['runtime']['device'] = 'cpu'
        old = deepcopy(c); old['model'].pop('input_normalization', None)
        self.assertEqual(training_identity(old), training_identity(c))
        p = Cylinder(); m = build_model(p,c)
        old_state = {k:v for k,v in m.state_dict().items() if k != 'input_center'}
        self.assertNotIn('input_center',m.state_dict())
        m.load_state_dict(old_state, strict=True)
        x = torch.rand(12,2)
        torch.testing.assert_close(m(x), m.model(2*x/m.input_scale-1)*m.output_scale, rtol=0, atol=0)
        for norm in ('diameter','height'):
            other = deepcopy(c); other['model']['input_normalization'] = norm
            validate_config(other)
            self.assertNotEqual(training_identity(old), training_identity(other))
        c['model']['input_normalization']='invalid'
        with self.assertRaises(ValueError): validate_config(c)
