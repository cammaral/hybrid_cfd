import copy
import torch
import numpy as np
import pytest
from utils.config import load
from method.flow import FlowNet
from method.entanglement import layer_edges, TOPOLOGIES
from equation.navier_stokes import residual
from utils.scrambling import measure,operator_size_from_unitary
from optimize.losses import loss_parts
from utils.sampling import sample_bundle,points


@pytest.mark.parametrize('method',['MLP','HSWAP'])
def test_hard_solid_boundaries_and_pde_gradients(method):
    cfg=load()
    cfg['model'].update(method=method,hidden=6,base_blocks=2,n_qubits=3,n_layers=1,
                        range_pattern='original',hard_solid_bc=False)
    soft=FlowNet(cfg,torch.device('cpu'),torch.float64)
    cfg['model']['hard_solid_bc']=True
    hard=FlowNet(cfg,torch.device('cpu'),torch.float64)
    hard.load_state_dict(soft.state_dict())
    g=cfg['problem']['geometry'];angle=torch.arange(64,dtype=torch.float64)*(2*np.pi/64)
    cylinder=torch.stack((g['center_x']+g['diameter']/2*angle.cos(),
                          g['center_y']+g['diameter']/2*angle.sin(),torch.full_like(angle,20)),1)
    walls=torch.tensor([[.1,0.,20.],[1.,g['height'],20.]],dtype=torch.float64)
    boundary=torch.cat((walls,cylinder))
    assert hard(boundary)[:,:2].abs().max()<1e-12
    torch.testing.assert_close(hard(boundary)[:,2],soft(boundary)[:,2],atol=0,rtol=0)
    interior=torch.tensor([[.4,.15,20.],[.7,.3,20.]],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(hard,(interior,),atol=1e-5,rtol=1e-3)
    r=residual(hard,interior,g);r.square().mean().backward()
    grads=[p.grad for p in hard.parameters() if p.requires_grad]
    assert grads and all(v is not None and torch.isfinite(v).all() for v in grads)


def test_source_exact_original():
    edges=layer_edges('original',8,8)
    assert [targets[0][1] for targets in edges]==[1,2,3,4,5,6,7,1]
    assert all(len(e)==8 for e in edges)


def test_five_topologies_match_seven_cnot_budget():
    for pattern in TOPOLOGIES:
        es=layer_edges(pattern,8,4)
        assert len(es)==4 and all(len(layer)==7 for layer in es)
        assert all(a!=b and 0<=a<8 and 0<=b<8 for layer in es for a,b in layer)


def test_scrambling_uses_exact_forward_edge_order():
    cfg=load()
    cfg['model'].update(n_qubits=8,n_layers=2,hidden=6,base_blocks=2,
                        range_pattern='supercube')
    torch.manual_seed(123)
    m=FlowNet(cfg,torch.device('cpu'),torch.float32)
    assert m.entanglement_edges==layer_edges('supercube',8,2)
    assert m.quantum_layer.entanglement_edges==m.entanglement_edges
    assert len(m.quantum_layer._cnot_names[0])==7
    assert len(m.quantum_layer._cnot_names[1])==7


def test_operator_size_identity_unitary():
    U=torch.eye(16,dtype=torch.complex128)
    for q in range(4):
        assert abs(operator_size_from_unitary(U,q)-1)<1e-12


def test_operator_size_unitary_conservation():
    cfg=load();cfg['model'].update(n_qubits=3,n_layers=2,hidden=6,base_blocks=2,range_pattern='original')
    torch.manual_seed(9)
    net=FlowNet(cfg,torch.device('cpu'),torch.float32)
    m=measure(net.quantum_layer)
    assert 1 <= m['operator_size'] <= 3+1e-6


def test_stable_geometry_sampling():
    cfg=load();rg=np.random.default_rng(2);p=cfg['problem']
    xy=points(200,'interior',p,rg)
    g=p['geometry'];radius=g['diameter']/2
    assert np.all((xy[:,0]-g['center_x'])**2+(xy[:,1]-g['center_y'])**2>=radius**2)
    assert set(np.unique(xy[:,2])).issubset(set(p['reynolds']['cfd_train']))


def test_hybrid_frozen_trainable_initial_equivalence():
    cfg=load();cfg['model'].update(n_qubits=3,n_layers=2,hidden=6,base_blocks=2,range_pattern='original')
    torch.manual_seed(17)
    model_a=FlowNet(cfg,torch.device('cpu'),torch.float32)
    cfg2=copy.deepcopy(cfg);cfg2['model']['freeze_quantum']=True
    torch.manual_seed(17)
    model_b=FlowNet(cfg2,torch.device('cpu'),torch.float32)
    x=torch.tensor([[0.4,0.1,20.]],dtype=torch.float32)
    assert torch.allclose(model_a(x),model_b(x),atol=1e-6)
    assert not model_b.quantum_layer.weights.requires_grad
    assert model_a.quantum_layer.weights.requires_grad


def test_navier_stokes_second_derivative_and_loss():
    cfg=load();cfg['model'].update(n_qubits=3,n_layers=2,hidden=6,base_blocks=2,range_pattern='original')
    cfg['sampling'].update(interior=3,inlet=3,outlet=3,walls=3,cylinder=3)
    net=FlowNet(cfg,torch.device('cpu'),torch.float32)
    x=torch.tensor([[0.4,0.15,15.],[0.5,0.22,25.]],dtype=torch.float32)
    r=residual(net,x,cfg['problem']['geometry'])
    assert r.shape==(2,3)
    bundle=sample_bundle(cfg,42,torch.device('cpu'),torch.float32)
    loss,_=loss_parts(net,cfg,bundle)
    loss.backward()
    assert torch.isfinite(loss)
    assert net.quantum_layer.weights.grad is not None
    assert torch.isfinite(net.quantum_layer.weights.grad).all()


def test_classical_output():
    c=load();c['model']['method']='MLP';c['model']['hidden']=8;c['model']['base_blocks']=2
    model=FlowNet(c,torch.device('cpu'),torch.float32)
    y=model(torch.tensor([[0.4,0.2,30.0]],dtype=torch.float32))
    assert y.shape==(1,3)


def test_complete_frozen_run_records_scrambling(tmp_path):
    from optimize.trainer import train
    import json
    cfg=load()
    cfg['model'].update(n_qubits=3,n_layers=2,hidden=6,base_blocks=2,
                        freeze_quantum=True,range_pattern='original')
    cfg['training'].update(steps=2,log_every=1,checkpoint_every=0,device='cpu')
    cfg['sampling'].update(interior=3,inlet=3,outlet=3,walls=3,cylinder=3)
    cfg['scrambling']['compute_every']=1
    out=tmp_path/'frozen'
    result=train(cfg,out)
    assert result['status']=='completed'
    assert result['test']=={}  # test CFD must stay held out for post-selection
    assert abs(result['scrambling_initial']['operator_size']-
               result['scrambling_final']['operator_size'])<1e-9
    assert (out/'scrambling_history.csv').exists()
    assert (out/'config_used.json').exists() and (out/'final.pt').exists()
    assert json.loads((out/'metrics.json').read_text())['status']=='completed'


def test_pressure_error_ignores_additive_gauge(tmp_path):
    from utils.reference import evaluate
    class Pred(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.tensor(0.0))
            self.geometry={'mean_velocity':.2}
        def forward(self,x):
            # Ground truth plus a CONSTANT gauge shift in pressure only.
            return torch.stack((x[:,0]*0,x[:,0]*0,x[:,0]+5.0),dim=-1)
    x=np.array([[.1,.1,20.0],[.2,.1,20.0],[.3,.1,20.0]])
    y=np.column_stack((np.zeros(3),np.zeros(3),x[:,0]))
    np.savez(tmp_path/'re20.npz',x=x,y=y,vol=np.ones(3))
    m=evaluate(Pred(),tmp_path,[20.0],torch.device('cpu'),torch.float32)
    assert m['20']['relative_l2']['p']<1e-4
    assert m['20']['pressure_relative_l2_raw']>1.0
