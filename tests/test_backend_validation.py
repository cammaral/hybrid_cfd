"""Small reproducible backend checks; hardware absence is the only GPU skip."""
import csv
import itertools
import math
from copy import deepcopy

import pytest
import torch

from classical.train import make_run_config, run_classical
from method.torch_qnn import TorchStatevectorLayer, TorchQuantumNeuralNetwork
from method.entanglement import PATTERNS, configure_topology
from optimize.trainer import train
from run_backend_check import check_backend
from utils.config import load
from utils.scrambling import measure, operator_size_from_unitary, unitary_from_layer

BACKENDS = [
    ('cpu', torch.float32), ('cpu', torch.float64),
    pytest.param('mps', torch.float32, marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason='No MPS hardware')),
    pytest.param('cuda', torch.float32, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='No CUDA hardware')),
    pytest.param('cuda', torch.float64, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='No CUDA hardware')),
]


def small_config(device='cpu', dtype=torch.float32):
    cfg=load()
    cfg['model'].update(method='HSWAP',n_qubits=3,n_layers=2,
                        hidden=6,base_blocks=2,range_pattern='original')
    cfg['training'].update(device=device,dtype=str(dtype).removeprefix('torch.'))
    return cfg


def derivatives(layer, x, real_pair=False):
    y=layer._forward_real_pair(x) if real_pair else layer(x)
    first=[];second=[]
    for j in range(y.shape[1]):
        g=torch.autograd.grad(y[:,j].sum(),x,create_graph=True,retain_graph=True)[0]
        first.append(g)
        second.extend(torch.autograd.grad(g[:,k].sum(),x,create_graph=True,
                                           retain_graph=True)[0] for k in range(x.shape[1]))
    # Backpropagate through second derivatives, as required by a PDE loss.
    objective=y.square().sum()+sum(t.square().sum() for t in second)
    wg=torch.autograd.grad(objective,layer.weights)[0]
    return [v.detach().cpu() for v in (y,*first,*second,wg)]


@pytest.mark.parametrize('device,dtype',BACKENDS)
@pytest.mark.parametrize('reupload',[False, True])
def test_complex_real_pair_and_backend_derivatives(device,dtype,reupload):
    torch.manual_seed(51)
    specs=[((0,'Z'),),((1,'X'),),((2,'Y'),),((0,'X'),(2,'Y'))]
    reference=TorchStatevectorLayer(3,2,specs,dtype=dtype,data_reuploading=reupload)
    candidate=deepcopy(reference).to(device)
    x=torch.randn(1,3,dtype=dtype)
    expected=derivatives(reference,x.clone().requires_grad_())
    actual=derivatives(candidate,x.to(device).requires_grad_(),real_pair=True)
    # float32 includes accumulated trig/matmul/autograd rounding on Metal.
    tol=3e-4 if dtype==torch.float32 else 1e-10
    for a,b in zip(actual,expected):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a,b,atol=tol,rtol=tol)
    # Confirm the selected forward agrees too (native complex on CPU/CUDA).
    torch.testing.assert_close(candidate(x.to(device)).detach().cpu(),expected[0],
                               atol=tol,rtol=tol)


@pytest.mark.parametrize('device,dtype',BACKENDS)
@pytest.mark.parametrize('method,frozen',[('MLP',False),('HSWAP',False),('HSWAP',True)])
def test_pde_optimizer_and_scrambling(device,dtype,method,frozen):
    cfg=small_config(device,dtype)
    cfg['model'].update(method=method,freeze_quantum=frozen)
    result=check_backend(cfg)
    assert math.isfinite(result['loss'])
    if method=='HSWAP':
        assert 1-1e-10 <= result['operator_size'] <= 3+1e-10
        if frozen:
            assert result['scrambling_initial']==result['scrambling_final']


@pytest.mark.parametrize('device,dtype',BACKENDS)
def test_scrambling_cpu_double_snapshot_preserves_layer(device,dtype):
    torch.manual_seed(8)
    layer=TorchStatevectorLayer(3,2,[((0,'Z'),)],dtype=dtype).to(device)
    layer(torch.ones(1,3,device=device,dtype=dtype)).sum().backward()
    before=layer.weights.detach().clone(); grad=layer.weights.grad.clone()
    # Exact same rounded weights, analysed in CPU float64.
    cpu=deepcopy(layer).cpu().double()
    u=unitary_from_layer(layer)
    assert u.device.type=='cpu' and u.dtype==torch.complex128
    assert not u.requires_grad and u.grad_fn is None
    torch.testing.assert_close(u,unitary_from_layer(cpu),atol=1e-12,rtol=1e-12)
    assert measure(layer)==measure(cpu)
    assert torch.equal(layer.weights,before) and torch.equal(layer.weights.grad,grad)
    assert layer.weights.device.type==device and layer.weights.dtype==dtype
    torch.testing.assert_close(u.conj().T@u,torch.eye(8,dtype=u.dtype),atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('pattern',PATTERNS)
def test_scrambling_unitary_matches_circuit(pattern):
    torch.manual_seed(5)
    qnn=TorchQuantumNeuralNetwork(n_qubits=8,n_layers=2,dtype=torch.float64)
    configure_topology(qnn,pattern)
    layer=qnn.q_layer
    u=unitary_from_layer(layer)
    # RX(0) leaves |0>; compare actual measurements with U|0>.
    probabilities=u[:,0].abs().square()
    basis=torch.arange(256)
    expected=torch.stack([((1-2*((basis>>(7-j))&1))*probabilities).sum() for j in range(8)])
    torch.testing.assert_close(layer(torch.zeros(1,8,dtype=torch.float64))[0],expected,
                               atol=1e-12,rtol=1e-12)


def test_operator_size_against_explicit_pauli_expansion():
    torch.manual_seed(3)
    layer=TorchStatevectorLayer(2,2,[((0,'Z'),)],dtype=torch.float64)
    u=unitary_from_layer(layer)
    paulis=[torch.eye(2),torch.tensor([[0,1],[1,0]]),
            torch.tensor([[0,-1j],[1j,0]]),torch.diag(torch.tensor([1,-1]))]
    paulis=[p.to(torch.complex128) for p in paulis]
    for readout in range(2):
        z=torch.kron(paulis[3],paulis[0]) if readout==0 else torch.kron(paulis[0],paulis[3])
        o=u.conj().T@z@u
        size=0.
        for i,j in itertools.product(range(4),repeat=2):
            coeff=torch.trace(torch.kron(paulis[i],paulis[j])@o)/4
            size+=float(coeff.abs().square())*((i!=0)+(j!=0))
        assert operator_size_from_unitary(u,readout)==pytest.approx(size,abs=1e-12)
    single=TorchStatevectorLayer(1,2,[((0,'Z'),)])
    assert measure(single)['operator_size']==pytest.approx(1,abs=1e-12)


@pytest.mark.parametrize('device,dtype',BACKENDS)
@pytest.mark.parametrize('mode',['classical','trainable','frozen'])
def test_training_artifacts(tmp_path,device,dtype,mode):
    out=tmp_path/mode
    if mode=='classical':
        cfg=make_run_config('configs/common.yaml','configs/classical.yaml',re=20,
                            steps=2,width=6,blocks=2,device=device,
                            dtype=str(dtype).removeprefix('torch.'))
        cfg['sampling'].update(interior=4,inlet=4,outlet=4,walls=4,cylinder=4)
        cfg['training'].update(evaluate_physics=False,evaluate_every=0,checkpoint_every=1)
        cfg['data']['directory']=str(tmp_path/'no_cfd')
        metrics=run_classical(cfg,out)
    else:
        cfg=small_config(device,dtype)
        cfg['model']['freeze_quantum']=mode=='frozen'
        cfg['data']['directory']=str(tmp_path/'no_cfd')
        metrics=train(cfg,out,smoke=True)
        assert metrics['scrambling_initial'] is not None
        assert metrics['scrambling_final'] is not None
        assert len(list(csv.DictReader((out/'scrambling_history.csv').open())))==2
    assert metrics['status']=='completed'
    for name in ('initial.pt','final.pt','checkpoint.pt','metrics.json','config_used.json'):
        assert (out/name).is_file()
    rows=list(csv.DictReader((out/'history.csv').open()))
    assert len(rows)==2 and all(math.isfinite(float(r['total'])) for r in rows)
    initial=torch.load(out/'initial.pt',map_location='cpu',weights_only=True)
    final=torch.load(out/'final.pt',map_location='cpu',weights_only=True)
    assert any(not torch.equal(initial[k],final[k]) for k in initial)
    if mode!='classical':
        key='model.qnn.q_layer.weights'
        assert torch.equal(initial[key],final[key])==(mode=='frozen')


def test_quantum_module_dtype_moves_and_mismatched_input():
    layer=TorchStatevectorLayer(2,1,[((0,'Z'),)]).float()
    assert layer(torch.zeros(1,2)).dtype==torch.float32
    with pytest.raises(ValueError,match='match weights'):
        layer(torch.zeros(1,2,dtype=torch.float64))
    layer.double()
    assert layer(torch.zeros(1,2,dtype=torch.float64)).dtype==torch.float64
