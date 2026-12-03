from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import yaml
from run_pinn import run

class TestRunner(unittest.TestCase):
    def test_skip_extend_and_repeat(self):
        c=yaml.safe_load(Path('configs/pinn.yaml').read_text())
        c['training']['seed']=42
        c['runtime']['device']='cpu'
        c['model'].update(hidden=4,blocks=2)
        c['sampling']={k:4 for k in ('interior','inlet','walls','cylinder','outlet','initial')}
        c['sampling']['resample_every']=0
        c['data'].update(case=None,count=0)
        c['training'].update(steps=2,save_every=1,log_every=1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c['runtime']['output_dir']=str(root/'results')
            config=root/'pinn.yaml';config.write_text(yaml.safe_dump(c))
            folder=run('configs/equation.yaml',config)
            self.assertIn('mlp_h4_b2',folder.name)
            self.assertIn('_n0_seed42_',folder.name)
            before=(folder/'checkpoint.pt').stat().st_mtime_ns
            self.assertEqual(run('configs/equation.yaml',config),folder)
            self.assertEqual(before,(folder/'checkpoint.pt').stat().st_mtime_ns)
            with self.assertRaises(ValueError):run('configs/equation.yaml',config,steps=3)
            self.assertEqual(run('configs/equation.yaml',config,steps=3,resume=True),folder)
            self.assertEqual(json.loads((folder/'run.json').read_text())['steps'],3)
            repeat=run('configs/equation.yaml',config,rerun=True)
            self.assertNotEqual(folder,repeat)
            seeded=run('configs/equation.yaml',config,seed=43,resume=True)
            self.assertIn('_seed43_',seeded.name)
            self.assertNotEqual(folder,seeded)
            c['training']['loss_weights']['inlet']=2
            config.write_text(yaml.safe_dump(c))
            version=run('configs/equation.yaml',config)
            self.assertEqual(version.name,folder.name+'__v2')
            c['training']['learning_rate']=.002;config.write_text(yaml.safe_dump(c))
            other=run('configs/equation.yaml',config)
            self.assertNotEqual(folder,other)
