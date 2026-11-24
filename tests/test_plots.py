from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from evaluation.plots import load_runs, plot_history, plot_metrics, plot_fields

class TestPlots(unittest.TestCase):
    def test_seeds_selection_statistics_and_alignment(self):
        equation=yaml.safe_load(Path('configs/equation.yaml').read_text())
        cfg=yaml.safe_load(Path('configs/pinn.yaml').read_text())
        cfg['data'].update(case=None,count=0)
        cfg['model']['hidden']=64
        x=np.array([[.4,.1],[.6,.3],[1.,.1]])
        expected=np.array([[1.,2.,3.],[2.,3.,4.],[3.,4.,5.]])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg['runtime']['output_dir']=str(root/'results')
            eqfile=root/'equation.yaml';eqfile.write_text(yaml.safe_dump(equation))
            config=root/'pinn.yaml';config.write_text(yaml.safe_dump(cfg))
            for seed,steps,name in ((42,5,'seed42_old'),(42,10,'seed42'),(43,10,'seed43')):
                folder=root/'results'/f"re{equation['reynolds']:g}_{equation['mode']}"/name;folder.mkdir(parents=True)
                saved=deepcopy(cfg);saved['training'].update(seed=seed,steps=steps)
                (folder/'equation.yaml').write_text(yaml.safe_dump(equation))
                (folder/'pinn.yaml').write_text(yaml.safe_dump(saved))
                (folder/'run.json').write_text(json.dumps(dict(status='completed',steps=steps)))
                fields={f:dict(rmse=.1*(seed-41),mae=.1,relative_l2=.2) for f in ('u','v','p')}
                (folder/'metrics.json').write_text(json.dumps(dict(reference_available=True,fields=fields)))
                (folder/'reference.json').write_text(json.dumps(dict(case='same',seed=2025)))
                (folder/'history.csv').write_text('step,total\n1,2\n2,1\n')
                np.savez(folder/'evaluation.npz',x=x,expected=expected,predicted=expected+.1*(seed-41),indices=np.arange(3))
            runs=load_runs(eqfile,config,[42,43,44])
            self.assertEqual([r['seed'] for r in runs],[42,43])
            self.assertEqual([r['steps'] for r in runs],[10,10])
            self.assertEqual(runs[0]['folder'].name,'seed42')
            fig=plot_metrics(runs)
            self.assertAlmostEqual(fig.axes[0].lines[1].get_ydata()[0],.15)
            plot_history(runs)
            for field in ('speed','u','v','p'):plot_fields(runs,field,seed=None)
            cfg['model']['hidden']=[64,128]
            config.write_text(yaml.safe_dump(cfg))
            with self.assertRaises(ValueError):load_runs(eqfile,config,[42,43])
            filtered=load_runs(eqfile,config,[42,43],parameters={'model.hidden':64})
            self.assertEqual(len(filtered),2)
            runs[1]['steps']=9
            with self.assertRaises(ValueError):plot_metrics(runs)
            with self.assertRaises(ValueError):plot_fields(runs,seed=None)
            plt.close('all')
