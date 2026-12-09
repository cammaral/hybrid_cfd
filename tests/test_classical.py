"""End-to-end software correctness checks, NOT validation against real CFD."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from classical.train import make_run_config,run_classical,final_test
from classical.reference import split_indices,evaluate_reference
from equation.navier_stokes import residual
from method.flow import FlowNet
from utils.sampling import sample_bundle

ROOT=Path(__file__).resolve().parents[1]


def config(mode='fixed',re=20.,steps=2):
    c=make_run_config(ROOT/'configs/common.yaml',ROOT/'configs/classical.yaml',
                      mode=mode,re=re,steps=steps,device='cpu',width=8,blocks=2,interior=8,
                      evaluate_every=1)
    c['sampling'].update(interior=8,inlet=8,outlet=8,walls=8,cylinder=8)
    c['training'].update(evaluate_physics=False,checkpoint_every=1,log_every=0)
    c['data']['require_approved']=False  # Explicit synthetic software fixtures only.
    return c


def test_reynolds_viscosity_poiseuille_residual():
    geo={'mean_velocity':.2,'diameter':.1,'height':.41}
    class Poiseuille(torch.nn.Module):
        def forward(self,x):
            nu=geo['mean_velocity']*geo['diameter']/x[:,2]
            u=6*geo['mean_velocity']*x[:,1]*(geo['height']-x[:,1])/geo['height']**2
            p=-12*nu*geo['mean_velocity']*x[:,0]/geo['height']**2
            return torch.stack((u,x[:,1]*0,p),-1)
    xyz=torch.tensor([[.7,.05,10],[1.,.3,20],[.4,.21,40]],dtype=torch.float64)
    r=residual(Poiseuille(),xyz,geo)
    assert torch.max(abs(r))<1e-9


def test_sampling_excludes_cylinder_and_fixed_re():
    c=config()
    sample=sample_bundle(c,7,'cpu',torch.float32)
    pts=sample['interior'].numpy()
    g=c['problem']['geometry']
    r2=(pts[:,0]-g['center_x'])**2+(pts[:,1]-g['center_y'])**2
    assert np.all(r2>=.25*g['diameter']**2)
    assert np.all(pts[:,2]==20.)


def test_splits_disjoint_reproducible():
    a=split_indices(100,2026);b=split_indices(100,2026)
    for k in a: assert np.array_equal(a[k],b[k])
    assert set(a['train']).isdisjoint(a['validation'])
    assert set(a['test']).isdisjoint(a['validation'])
    assert len(set(np.concatenate(list(a.values()))))==100


def test_smoke_fixed_without_cfd(tmp_path):
    c=config();c['data']['directory']=str(tmp_path/'missing')
    out=tmp_path/'fixed'
    metrics=run_classical(c,out)
    assert metrics['status']=='completed'
    assert not metrics['has_complete_validation_cfd']
    assert metrics['checkpoint_selection']=='last_step_no_CFD'
    assert (out/'final.pt').exists() and (out/'checkpoint.pt').exists()
    assert len((out/'history.csv').read_text().splitlines())==3
    assert run_classical(c,out,resume=True)['status']=='completed'
    with pytest.raises(FileNotFoundError):final_test(out)


def test_smoke_parametric_without_cfd(tmp_path):
    c=config(mode='parametric');c['data']['directory']=str(tmp_path/'missing')
    result=run_classical(c,tmp_path/'param')
    assert result['training_reynolds']==[10,20,30,40,50]
    assert result['validation_reynolds']==[15,25,35,45]
    assert not result['has_complete_validation_cfd']


def test_validate_and_select_best_with_synthetic_npz(tmp_path):
    # Artificial reference tests the SOFTWARE path only, not CFD accuracy.
    c=config();c['data']['directory']=str(tmp_path/'ref')
    directory=Path(c['data']['directory']);directory.mkdir()
    x=np.column_stack((np.linspace(.4,1.7,40),np.linspace(.07,.3,40),np.full(40,20.)))
    y=np.zeros((40,3));vol=np.ones(40)
    np.savez_compressed(directory/'re20.npz',x=x,y=y,vol=vol)
    result=run_classical(c,tmp_path/'fixed_ref',require_cfd=True)
    assert result['has_complete_validation_cfd']
    assert result['checkpoint_selection']=='CFD_validation'
    assert result['selected_step'] in (1,2)
    assert (tmp_path/'fixed_ref'/'best.pt').exists()
    test=final_test(tmp_path/'fixed_ref')
    assert test['split']=='test'
    assert test['by_reynolds']['20']['n']==8
    with pytest.raises(FileExistsError): final_test(tmp_path/'fixed_ref')


def test_resume_interrupted_run_matches_uninterrupted(tmp_path, monkeypatch):
    import classical.train as training_mod
    c=config(steps=3);c['data']['directory']=str(tmp_path/'missing')
    original=training_mod.loss_parts
    calls={'n':0}
    def interrupt_after_one(*args,**kwargs):
        calls['n']+=1
        if calls['n']==2:
            raise RuntimeError('simulated interruption')
        return original(*args,**kwargs)
    monkeypatch.setattr(training_mod,'loss_parts',interrupt_after_one)
    out=tmp_path/'interrupted'
    with pytest.raises(RuntimeError,match='simulated interruption'):
        run_classical(c,out)
    monkeypatch.setattr(training_mod,'loss_parts',original)
    assert (out/'checkpoint.pt').exists()
    resumed=run_classical(c,out,resume=True)
    assert resumed['status']=='completed'
    assert [int(z['step']) for z in __import__('csv').DictReader((out/'history.csv').open())]==[1,2,3]
    untouched=tmp_path/'uninterrupted'
    run_classical(c,untouched)
    state_a=torch.load(out/'final.pt',weights_only=True)
    state_b=torch.load(untouched/'final.pt',weights_only=True)
    for key in state_a:
        assert torch.equal(state_a[key],state_b[key]), key


def test_resume_before_first_checkpoint_preserves_history(tmp_path,monkeypatch):
    import classical.train as module
    c=config(steps=2);c['training']['checkpoint_every']=500
    c['data']['directory']=str(tmp_path/'missing')
    original=module.loss_parts;calls=0
    def interrupted(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('before checkpoint')
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'loss_parts',interrupted)
    out=tmp_path/'resume_initial'
    with pytest.raises(RuntimeError,match='before checkpoint'):run_classical(c,out)
    monkeypatch.setattr(module,'loss_parts',original)
    assert not (out/'checkpoint.pt').exists()
    run_classical(c,out,resume=True)
    assert len(list(out.glob('history_interrupted_*.csv')))==1
    assert len((out/'history.csv').read_text().splitlines())==3
