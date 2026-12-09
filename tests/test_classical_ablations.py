"""Software-only ablation fixtures. Artificial fields here are NOT CFD references."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from classical.ablations import GROUPS,configurations,identity
from classical.train import make_run_config,run_classical
from classical.reference import get_training_data
from method.flow import FlowNet
from optimize.losses import loss_parts
from utils.sampling import sample_bundle
from utils.reference import load_snapshot

VARIANTS=[(g,p.stem) for g in GROUPS for p in sorted(Path('configs/ablations',g).glob('*.yaml'))
          if g!='data' or p.stem=='D0_0']


@pytest.mark.parametrize('group,variant',VARIANTS)
def test_ablation_training_smoke(tmp_path,group,variant):
    _,cfg=next(configurations(group,[42],2,'cpu',smoke=True,variants=[variant]))
    cfg['training']['evaluate_physics']=False
    cfg['data']['directory']=str(tmp_path/'missing')
    result=run_classical(cfg,tmp_path/'run')
    assert result['status']=='completed'
    assert np.isfinite(result['loss_final_step'])
    if variant=='E5_lbfgs':assert result['loss_evaluations']>2
    if variant=='C3_residual_replace':assert result['adaptive_candidate_points']>0


@pytest.mark.parametrize('normalization,expected',[('minmax',[2/2.2,2/.41]),('diameter',[10.,10.]),('height',[1/.41,1/.41])])
def test_normalization_chain_rule(normalization,expected):
    cfg=make_run_config('configs/common.yaml','configs/classical.yaml',width=4,blocks=1,device='cpu')
    cfg['model']['input_normalization']=normalization
    net=FlowNet(cfg,torch.device('cpu'),torch.float64)
    net.model=torch.nn.Identity()
    x=torch.tensor([[.6,.25,30.]],dtype=torch.float64,requires_grad=True)
    y=net(x)
    du=torch.autograd.grad(y[:,0].sum(),x,retain_graph=True)[0]
    dv=torch.autograd.grad(y[:,1].sum(),x)[0]
    assert du[0,0].item()==pytest.approx(.2*expected[0])
    assert dv[0,1].item()==pytest.approx(.2*expected[1])


def test_re_sampling_and_focused_budget():
    cfg=make_run_config('configs/common.yaml','configs/classical.yaml',device='cpu')
    cfg['sampling'].update(interior=101,inlet=3,outlet=3,walls=3,cylinder=3,spatial='focused')
    a=sample_bundle(cfg,8,'cpu',torch.float64)
    assert a['interior'].shape==(101,3)
    assert set(a['interior'][:,2].tolist())<={10,20,30,40,50}
    xy=a['interior'];r=torch.hypot(xy[:,0]-.2,xy[:,1]-.2)
    assert torch.all(r>=.05)
    cfg['problem']['reynolds']['collocation']='uniform'
    b=sample_bundle(cfg,8,'cpu',torch.float64)['interior'][:,2]
    assert b.min()>=10 and b.max()<=50
    assert any(v not in {10,20,30,40,50} for v in b.tolist())


def test_supervision_only_training_re_and_mean_invariance(tmp_path):
    cfg=make_run_config('configs/common.yaml','configs/classical.yaml',width=4,blocks=1,device='cpu')
    cfg['data'].update(directory=str(tmp_path),count_per_re=4,require_approved=False)
    for re in cfg['problem']['reynolds']['cfd_train']:
        x=np.tile([.6,.2,re],(8,1));np.savez(tmp_path/f're{re}.npz',x=x,y=np.zeros((8,3)),vol=np.ones(8))
    x,y=get_training_data(cfg,False,'cpu',torch.float32)
    assert set(x[:,2].tolist())=={10,20,30,40,50}
    net=FlowNet(cfg,torch.device('cpu'),torch.float32)
    cfg['sampling'].update(interior=2,inlet=2,outlet=2,walls=2,cylinder=2)
    bundle=sample_bundle(cfg,7,'cpu',torch.float32)
    _,a=loss_parts(net,cfg,bundle,(x,y))
    _,b=loss_parts(net,cfg,bundle,(x.repeat(4,1),y.repeat(4,1)))
    for k in ('data_u','data_v','data_p'):torch.testing.assert_close(a[k],b[k])
    # Reserved files have never been supplied: no loader can accidentally use them.
    assert not (tmp_path/'re15.npz').exists()


def test_config_hash_covers_all_factors():
    _,c=next(configurations('sampling',[42],10,'cpu'))
    for section,key,value in [('model','activation','sine'),('data','count_per_re',64),('training','scheduler','none')]:
        d=deepcopy(c);d[section][key]=value
        assert identity(c)!=identity(d)


def test_snapshot_rejects_nonfinite(tmp_path):
    np.savez(tmp_path/'re10.npz',x=np.array([[.6,.2,10.]]),y=np.array([[np.nan,0,0]]),vol=[1])
    with pytest.raises(ValueError,match='nonfinite'):load_snapshot(tmp_path,10)


def test_single_pinn_entrypoint_campaign_dry_run(capsys):
    from run_classical import main
    main(['--config','configs/campaigns/pinn.yaml','--group','data','--dry-run'])
    output=capsys.readouterr().out
    assert output.count('PLAN')==15  # Five data variants, three training seeds.
    assert 'D4_4096' in output


@pytest.mark.parametrize('adaptive',[False,True])
def test_ablation_resume_preserves_strategy_state(tmp_path,monkeypatch,adaptive):
    import classical.train as module
    cfg=make_run_config('configs/common.yaml','configs/classical.yaml',steps=4,width=4,blocks=1,device='cpu')
    cfg['sampling'].update(interior=3,inlet=3,outlet=3,walls=3,cylinder=3,
                           spatial='residual_adaptive' if adaptive else 'uniform',adaptive_every=2)
    cfg['training'].update(checkpoint_every=1,evaluate_physics=False,
                           loss_balance={'method':'gradient_ema','every':1})
    cfg['data']['directory']=str(tmp_path/'missing')
    original=module.loss_parts;calls=0
    def interrupt(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==3:raise RuntimeError('interrupted strategy')
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'loss_parts',interrupt)
    with pytest.raises(RuntimeError,match='interrupted'):run_classical(cfg,tmp_path/'resume')
    monkeypatch.setattr(module,'loss_parts',original)
    run_classical(cfg,tmp_path/'resume',resume=True);run_classical(cfg,tmp_path/'full')
    a=torch.load(tmp_path/'resume/final.pt',weights_only=True)
    b=torch.load(tmp_path/'full/final.pt',weights_only=True)
    for k in a:torch.testing.assert_close(a[k],b[k],atol=0,rtol=0)


@pytest.mark.parametrize('name',['none','cosine','step','exponential'])
def test_scheduler_budget_and_resume(name):
    from classical.strategies import make_scheduler
    settings={'scheduler':name,'steps':12,'learning_rate':1e-3,'min_learning_rate':1e-5}
    parameter=torch.nn.Parameter(torch.tensor(1.))
    opt=torch.optim.Adam([parameter],lr=1e-3);sched=make_scheduler(opt,settings)
    rates=[]
    for step in range(12):
        parameter.grad=torch.ones_like(parameter);opt.step()
        if sched:sched.step()
        rates.append(opt.param_groups[0]['lr'])
        if step==5:
            saved_opt=deepcopy(opt.state_dict());saved_sched=deepcopy(sched.state_dict()) if sched else None
    assert all(a>=b for a,b in zip(rates,rates[1:]))
    assert rates[-1]==pytest.approx(1e-3 if name=='none' else 1e-5,rel=1e-10)
    other=torch.nn.Parameter(torch.tensor(1.));resumed=torch.optim.Adam([other],lr=1e-3)
    resumed_sched=make_scheduler(resumed,settings);resumed.load_state_dict(saved_opt)
    if resumed_sched:resumed_sched.load_state_dict(saved_sched)
    resumed_rates=[]
    for _ in range(6):
        other.grad=torch.ones_like(other);resumed.step()
        if resumed_sched:resumed_sched.step()
        resumed_rates.append(resumed.param_groups[0]['lr'])
    assert resumed_rates==pytest.approx(rates[6:])


@pytest.mark.parametrize('activation',['gelu','softplus','sigmoid','mish'])
@pytest.mark.parametrize('device',['cpu',pytest.param('mps',marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(),reason='No MPS hardware'))])
def test_added_activation_pde_backward(activation,device):
    from equation.navier_stokes import residual
    cfg=make_run_config('configs/common.yaml','configs/classical.yaml',width=6,blocks=2,device=device)
    cfg['model']['activation']=activation
    net=FlowNet(cfg,torch.device(device),torch.float32)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    points=torch.tensor([[.6,.2,20.],[.8,.25,40.]],device=device)
    loss=residual(net,points,cfg['problem']['geometry']).square().mean();loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    before=[p.detach().clone() for p in net.parameters()];opt.step()
    assert any(not torch.equal(a,b) for a,b in zip(before,net.parameters()))
