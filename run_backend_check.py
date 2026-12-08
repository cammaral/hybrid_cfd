#!/usr/bin/env python3
"""Check actual BSE circuit and second-derivative backprop before GPU training."""
from __future__ import annotations
import argparse
import torch
from utils.config import load
from optimize.trainer import device_and_dtype
from method.flow import FlowNet
from method.entanglement import PATTERNS
from equation.navier_stokes import residual
from utils.scrambling import measure


def check_backend(cfg):
    """Exercise PDE double differentiation, backward, Adam and scrambling."""
    device,dtype=device_and_dtype(cfg['training'])
    torch.manual_seed(42)
    net=FlowNet(cfg,device,dtype)
    before={n:p.detach().clone() for n,p in net.named_parameters()}
    score0=measure(net.quantum_layer) if net.quantum_layer is not None else None
    points=torch.tensor([[0.4,0.15,20.0],[0.7,0.25,30.0]],dtype=dtype,device=device)
    x=points.detach().requires_grad_(True)
    out=net(x)
    grad=torch.autograd.grad(out.sum(),x,create_graph=True)[0]
    grad2=torch.autograd.grad(grad.sum(),x)[0]
    assert all(torch.isfinite(v).all() for v in (out,grad,grad2))
    opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=1e-3)
    loss=residual(net,points,cfg['problem']['geometry']).square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    for p in net.parameters():
        assert p.device == points.device and p.dtype == dtype
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None
    assert all(b.device == points.device for b in net.buffers())
    opt.step()
    assert any(not torch.equal(before[n],p) for n,p in net.named_parameters() if p.requires_grad)
    if net.quantum_layer is not None:
        q=net.quantum_layer.weights
        q_before=next(before[n] for n,p in net.named_parameters() if p is q)
        assert torch.equal(q_before,q) == (not q.requires_grad)
    trained={n:p.detach().clone() for n,p in net.named_parameters()}
    grads={n:None if p.grad is None else p.grad.clone() for n,p in net.named_parameters()}
    score=measure(net.quantum_layer) if net.quantum_layer is not None else None
    for n,p in net.named_parameters():
        assert torch.equal(trained[n],p)
        assert (p.grad is None if grads[n] is None else torch.equal(grads[n],p.grad))
    return {'device':str(device),'dtype':str(dtype),'loss':float(loss.detach().cpu()),
            'operator_size':None if score is None else score['operator_size'],
            'scrambling_initial':score0,'scrambling_final':score,
            'checks':'forward, first/second derivatives, backward, finite gradients, Adam update, device/dtype, frozen/trainable, diagnostics unchanged parameters/gradients'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda','mps','auto'],default='auto')
    p.add_argument('--dtype',choices=['float32','float64'],default='float32')
    p.add_argument('--mode',choices=['frozen','trainable'],default='trainable')
    p.add_argument('--method', choices=['MLP','HSWAP'], default='HSWAP')
    p.add_argument('--pattern', choices=PATTERNS, default='original')
    a=p.parse_args()
    cfg=load();cfg['training'].update(device=a.device,dtype=a.dtype)
    cfg['model']['freeze_quantum']=a.mode=='frozen'
    cfg['model']['method']=a.method
    cfg['model'].update(n_qubits=4 if a.pattern=='original' else 8,
                        n_layers=2,hidden=8,base_blocks=2,range_pattern=a.pattern)
    result=check_backend(cfg)
    print('PASS',a.method,a.mode,result)

if __name__=='__main__':main()
