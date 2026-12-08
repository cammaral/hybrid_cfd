import unittest
import numpy as np
import torch
from torch import nn
from evaluation.metrics import evaluate

class TestMetrics(unittest.TestCase):
    def test_holdout_and_known_errors(self):
        model=nn.Linear(2,3,dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.,0.],[0.,1.],[0.,0.]]));model.bias.zero_()
        x=np.arange(12,dtype=float).reshape(6,2)
        y=np.column_stack([x,np.zeros(6)]);y[:3]=9999
        ref=dict(x=x,y=y,test_indices=np.arange(3,6))
        metrics,pred=evaluate(model,ref,batch_size=2)
        self.assertEqual(metrics['count'],3)
        self.assertEqual(metrics['fields']['u']['rmse'],0)
        self.assertIsNone(metrics['fields']['p']['relative_l2'])
        np.testing.assert_array_equal(pred['x'],x[3:])
        with torch.no_grad():model.bias[2]=2
        metrics,_=evaluate(model,ref)
        self.assertEqual(metrics['fields']['p']['rmse'],2)
        self.assertTrue(model.training)
        self.assertEqual(evaluate(model,None),({'reference_available':False},None))
