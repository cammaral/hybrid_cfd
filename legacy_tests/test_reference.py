import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from data.reference import load_reference, select_supervision
from equation.cylinder import Cylinder

class TestReference(unittest.TestCase):
    def test_split_pressure_and_nested_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=Path(tmp);(case/'10').mkdir()
            p=Cylinder(density=2)
            saved={**vars(p),'nu':p.viscosity}
            (case/'config_used.json').write_text(json.dumps(saved))
            (case/'resumo.json').write_text(json.dumps(dict(completed=True,steady_converged=True)))
            xy=np.column_stack([np.linspace(.3,2,20),np.full(20,.3),np.zeros(20)])
            for name,values in [('C',xy),('U',np.ones((20,3))),('p',np.arange(20)[:,None]),('V',np.arange(1,21)[:,None])]:
                body='\n'.join('('+' '.join(map(str,r))+')' if len(r)==3 else str(r[0]) for r in values)
                kind='vector' if values.shape[1]==3 else 'scalar'
                (case/'10'/name).write_text(f'internalField nonuniform List<{kind}>\n20\n(\n{body}\n);')
            cfg=dict(case=str(case),times='latest',test_fraction=.2,seed=42)
            ref=load_reference(p,cfg);a=select_supervision(ref,3);b=select_supervision(ref,7)
            np.testing.assert_array_equal(a['indices'],b['indices'][:3])
            self.assertFalse(set(b['indices'])&set(ref['test_indices']))
            self.assertFalse(set(ref['validation_indices'])&set(ref['train_indices']))
            self.assertFalse(set(ref['validation_indices'])&set(ref['test_indices']))
            np.testing.assert_array_equal(ref['cell_volumes'],np.arange(1,21))
            self.assertEqual(len(select_supervision(ref,'all')['x']),14)
            np.testing.assert_array_equal(ref['y'][:,2],2*np.arange(20))
            self.assertEqual(len(select_supervision(ref,0)['x']),0)
            with self.assertRaises(ValueError):load_reference(Cylinder(reynolds=100),cfg)
            with self.assertRaises(ValueError):select_supervision(ref,15)
            self.assertIsNone(select_supervision(None,0))
