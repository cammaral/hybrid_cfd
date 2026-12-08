from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import torch
import yaml
from equation.cylinder import Cylinder
from optimize.trainer import train, validate_config

class TestTrainer(unittest.TestCase):
    def test_resume_matches_continuous_training(self):
        c=yaml.safe_load(Path('configs/pinn.yaml').read_text())
        c['training']['seed']=42
        c['runtime']['device']='cpu'
        c['model'].update(hidden=4,blocks=2)
        c['sampling']={k:6 for k in ('interior','inlet','walls','cylinder','outlet','initial')}
        c['sampling']['resample_every']=2
        c['training'].update(steps=4,save_every=1,log_every=4,lr_decay_every=2)
        c['runtime']['dtype']='float64'
        p=Cylinder()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full,hfull=train(p,c,None,root/'full')
            short=deepcopy(c);short['training']['steps']=2
            train(p,short,None,root/'resume')
            resumed,hresumed=train(p,c,None,root/'resume',resume=True)
            self.assertEqual(hfull,hresumed)
            for key,value in full.state_dict().items():
                torch.testing.assert_close(value,resumed.state_dict()[key],rtol=0,atol=0)
            self.assertTrue((root/'resume/equation.yaml').exists())
            self.assertTrue((root/'resume/pinn.yaml').exists())
            bad=deepcopy(c);bad['training']['loss_weights']['continuity']=0
            with self.assertRaises(ValueError):validate_config(bad)
