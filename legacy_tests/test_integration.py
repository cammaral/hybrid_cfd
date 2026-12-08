from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import yaml
from equation.cylinder import Cylinder
from data.sampling import sample_points
from optimize.trainer import train
from optimize.losses import compute_loss

class TestIntegration(unittest.TestCase):
    def test_transient_hybrid_and_quantum_training(self):
        cfg=yaml.safe_load(Path('configs/pinn.yaml').read_text())
        cfg['training']['seed']=42
        cfg['runtime']['device']='cpu'
        cfg['model'].update(hidden=4,blocks=3,n_qubits=2,n_layers=2,reuploading=True)
        cfg['sampling']={k:4 for k in ('interior','inlet','walls','cylinder','outlet','initial')}
        cfg['sampling']['resample_every']=1
        cfg['training'].update(steps=2,log_every=2,save_every=1)
        p=Cylinder(mode='transient',reynolds=100,end_time=.05)
        # Observações fabricadas apenas para testar o encadeamento, não validar física.
        data=dict(x=np.array([[.4,.1,.01],[.5,.2,.02]]),y=np.zeros((2,3)))
        with tempfile.TemporaryDirectory() as directory:
            for kind in ('hybrid','quantum'):
                c=deepcopy(cfg);c['model']['kind']=kind
                model,history=train(p,c,data,Path(directory)/kind)
                self.assertEqual(len(history),2)
                self.assertTrue(np.isfinite(history[-1]['total']))
                self.assertGreater(history[-1]['initial'],0)
                self.assertGreater(history[-1]['data_u'],0)
