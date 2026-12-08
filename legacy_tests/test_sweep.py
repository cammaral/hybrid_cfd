from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import yaml

from run_pinn import expand_grid, run_grid

class TestSweep(unittest.TestCase):
    def configs(self):
        eq=yaml.safe_load(Path('configs/equation.yaml').read_text())
        c=yaml.safe_load(Path('configs/pinn.yaml').read_text())
        c['training']['seed']=42
        c['runtime']['device']='cpu'
        c['sweep']={}
        c['model'].update(hidden=4,blocks=2)
        c['sampling']={k:4 for k in ('interior','inlet','walls','cylinder','outlet','initial')}
        c['sampling']['resample_every']=0
        c['data'].update(case=None,count=0)
        c['training'].update(steps=1,save_every=1,log_every=1)
        return eq,c

    def test_lists_precedence_and_dry_run(self):
        eq,c=self.configs();c['training']['seed']=[42,43,42]
        c['model']['hidden']=[4,8]
        c['data']['times']=['0.5','1']
        c['sweep']={'training.learning_rate':[.001,.002]}
        variants=expand_grid(eq,c)
        self.assertEqual(len(variants),8)
        self.assertTrue(all('data.times' not in v for v in variants))
        variants=expand_grid(eq,c,['model.hidden=[16]'],seeds=[99],steps=2)
        self.assertEqual(len(variants),2)
        self.assertTrue(all(v['training.seed']==99 and v['model.hidden']==16 for v in variants))
        with self.assertRaises(ValueError):expand_grid(eq,c,['model.unknown=[1]'])
        with self.assertRaises(ValueError):expand_grid(eq,c,['model.hidden=[]'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c['runtime']['output_dir']=str(root/'results')
            e=root/'equation.yaml';p=root/'pinn.yaml'
            e.write_text(yaml.safe_dump(eq));p.write_text(yaml.safe_dump(c))
            summary=run_grid(e,p,dry_run=True)
            self.assertEqual(len(summary['jobs']),8)
            self.assertFalse((root/'results').exists())

    def test_parallel_execution_and_skip(self):
        eq,c=self.configs()
        c['training']['seed']=[42,43]
        c['model']['hidden']=[4,8]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c['runtime']['output_dir']=str(root/'results')
            e=root/'equation.yaml';p=root/'pinn.yaml'
            e.write_text(yaml.safe_dump(eq));p.write_text(yaml.safe_dump(c))
            command=[sys.executable,'run_pinn.py','--equation',str(e),'--pinn',str(p),'--jobs','2']
            result=subprocess.run(command,capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            files=list((root/'results/sweeps').glob('*.json'))
            summary=json.loads(files[0].read_text())
            self.assertEqual(summary['workers'],2)
            self.assertEqual(len({job['pid'] for job in summary['jobs']}),2)
            self.assertEqual(summary['workers'],2)
            self.assertEqual(len(summary['jobs']),4)
            self.assertTrue(all(j['status']=='completed' for j in summary['jobs']))
            self.assertEqual(len({j['pid'] for j in summary['jobs']}),2)
            mtimes={j['folder']:(Path(j['folder'])/'checkpoint.pt').stat().st_mtime_ns for j in summary['jobs']}
            # Outra grade, sem paralelismo, deve reaproveitar tudo sem treinar.
            summary=run_grid(e,p,jobs=1)
            self.assertTrue(all(j['status']=='completed' for j in summary['jobs']))
            for j in summary['jobs']:
                path=Path(j['folder']);self.assertEqual(mtimes[str(path)],(path/'checkpoint.pt').stat().st_mtime_ns)
                saved=yaml.safe_load((path/'pinn.yaml').read_text())
                self.assertIsInstance(saved['training']['seed'],int)
                self.assertIsInstance(saved['model']['hidden'],int)

if __name__=='__main__':unittest.main()
