"""Testes do protocolo novo, com referencia CFD sintetica (nao validacao fisica)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
import numpy as np
import torch
from torch import nn
import yaml
from equation.cylinder import Cylinder
from evaluation.metrics import evaluate
from evaluation.physics import evaluate_force_coefficients, evaluate_mass_balance, evaluate_pressure_difference
from data.reference import load_reference
from data.sampling import sample_points
from optimize.trainer import train
from run_pinn import run, final_test


def config():
    c=yaml.safe_load(Path('configs/pinn.yaml').read_text())
    c['model'].update(hidden=4,blocks=2)
    c['runtime'].update(device='cpu',dtype='float64')
    c['training'].update(seed=42,steps=3,save_every=1,evaluate_every=1,log_every=3)
    c['sampling'].update({k:8 for k in ('interior','inlet','walls','cylinder','outlet','initial')})
    return c


def fake_case(case,p):
    (case/'10').mkdir(parents=True)
    (case/'config_used.json').write_text(json.dumps({**vars(p),'nu':p.viscosity}))
    (case/'resumo.json').write_text(json.dumps(dict(completed=True,steady_converged=True)))
    n=30
    xy=np.column_stack((np.linspace(.31,2,n),np.full(n,.2),np.zeros(n)))
    for name,a in [('C',xy),('U',np.zeros((n,3))),('p',np.zeros((n,1))),('V',np.linspace(1,3,n)[:,None])]:
        kind='vector' if a.shape[1]==3 else 'scalar'
        body='\n'.join('('+' '.join(map(str,r))+')' if len(r)==3 else str(r[0]) for r in a)
        (case/'10'/name).write_text(f'internalField nonuniform List<{kind}>\n{n}\n(\n{body}\n);')


class TestStage1(unittest.TestCase):
    def test_weighting_and_split(self):
        model=nn.Linear(2,3,dtype=torch.float64)
        with torch.no_grad(): model.weight.zero_();model.bias.zero_()
        x=np.array([[.4,.2],[.5,.2],[1.,.2]])
        y=np.array([[1.,0.,0.],[3.,0.,0.],[100.,0.,0.]])
        ref=dict(x=x,y=y,validation_indices=np.array([0,1]),test_indices=np.array([2]),cell_volumes=np.array([1.,3.,1.]))
        before=deepcopy(model.state_dict())
        m,_=evaluate(model,ref,problem=Cylinder(),split='validation')
        self.assertAlmostEqual(m['fields']['u']['weighted_rmse'],np.sqrt(7))
        self.assertAlmostEqual(m['fields']['u']['rmse'],np.sqrt(5))
        self.assertEqual(evaluate(model,ref)[0]['fields']['u']['rmse'],100)
        self.assertTrue(model.training)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k])

    def test_analytic_integrals(self):
        p=Cylinder(density=2)
        class LinearPressure(nn.Module):
            def forward(self,x):return torch.stack((x[:,0]*0,x[:,0]*0,3*x[:,0]+4),1)
        a=evaluate_force_coefficients(LinearPressure(),p,1024)
        expected=-3*np.pi*(p.diameter/2)**2/(.5*p.density*p.mean_velocity**2*p.diameter)
        self.assertAlmostEqual(a['cd'],expected,places=11);self.assertAlmostEqual(a['cl'],0,places=11)
        self.assertAlmostEqual(evaluate_pressure_difference(LinearPressure(),p)['delta_p_pa'],-3*p.diameter)
        class ConstantPressure(nn.Module):
            def forward(self,x):return torch.stack((x[:,0]*0,x[:,0]*0,x[:,0]*0+4),1)
        self.assertAlmostEqual(evaluate_force_coefficients(ConstantPressure(),p)['cd'],0,places=11)
        class Poiseuille(nn.Module):
            def forward(self,x):return torch.stack((p.inlet(x[:,1]),x[:,0]*0,x[:,0]*0),1)
        mass=evaluate_mass_balance(Poiseuille(),p,4096)
        self.assertLess(mass['relative_inlet_error'],1e-7);self.assertLess(mass['relative_inlet_outlet_imbalance'],1e-12)
        # Poiseuille nao satisfaz o cilindro: fluxo absoluto solido deve detectar isso.
        self.assertGreater(mass['relative_solid_absolute_flux'],0)

    def test_seed_independence_and_no_supervision(self):
        p=Cylinder();c=config();c['training']['steps']=2
        a=sample_points(p,c['sampling'],c['sampling']['seed'])
        c['training']['seed']=43
        b=sample_points(p,c['sampling'],c['sampling']['seed'])
        for name in a:torch.testing.assert_close(a[name],b[name])
        with tempfile.TemporaryDirectory() as d:
            empty=dict(x=np.empty((0,2)),y=np.empty((0,3)))
            model,h=train(p,c,empty,Path(d)/'a')
            x=np.array([[.4,.2],[.6,.2],[.8,.2]])
            ref=dict(x=x,y=np.ones((3,3)),validation_indices=np.array([0,1]),test_indices=np.array([2]))
            model2,h2=train(p,c,empty,Path(d)/'b',reference=ref)
            self.assertEqual(h,h2)
            for k,v in model.state_dict().items():torch.testing.assert_close(v,model2.state_dict()[k],rtol=0,atol=0)
            self.assertTrue(all(row['data_u']==row['data_v']==row['data_p']==0 for row in h2))
            self.assertTrue((Path(d)/'b/best_validation.pt').is_file())
            short=deepcopy(c);short['training']['steps']=1
            train(p,short,empty,Path(d)/'resume',reference=ref)
            resumed,hr=train(p,c,empty,Path(d)/'resume',resume=True,reference=ref)
            self.assertEqual(h2,hr)
            with (Path(d)/'resume/validation_history.csv').open() as f:
                self.assertEqual([int(r['step']) for r in csv.DictReader(f)],[1,2])
            for k,v in model2.state_dict().items():torch.testing.assert_close(v,resumed.state_dict()[k],rtol=0,atol=0)

    def test_runner_final_test(self):
        p=Cylinder(**yaml.safe_load(Path('configs/equation.yaml').read_text()))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);case=root/'case';fake_case(case,p)
            c=config();c['data'].update(case=str(case),count=0);c['runtime']['output_dir']=str(root/'results')
            conf=root/'pinn.yaml';conf.write_text(yaml.safe_dump(c))
            folder=run('configs/equation.yaml',conf)
            self.assertFalse((folder/'test_metrics.json').exists())
            m=json.loads((folder/'metrics.json').read_text());self.assertEqual(m['split'],'validation')
            self.assertTrue(m['volume_weighted_available'])
            physics=json.loads((folder/'physics_metrics.json').read_text());self.assertTrue(physics['available'])
            self.assertEqual(len(physics['force_quadrature']),3)
            before=(folder/'checkpoint.pt').stat().st_mtime_ns
            final_test(folder)
            t=json.loads((folder/'test_metrics.json').read_text());self.assertEqual(t['split'],'test');self.assertEqual(t['step'],m['step'])
            self.assertEqual(before,(folder/'checkpoint.pt').stat().st_mtime_ns)
            with self.assertRaises(ValueError):run('configs/equation.yaml',conf,steps=4,resume=True)
            # Campo V invalido nao pode ser silenciosamente usado.
            (case/'10/V').write_text('internalField nonuniform List<scalar> 1 (-1);')
            with self.assertRaises(ValueError):load_reference(p,c['data'])
