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


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda','mps','auto'],default='auto')
    p.add_argument('--dtype',choices=['float32','float64'],default='float32')
    p.add_argument('--mode',choices=['frozen','trainable'],default='trainable')
    p.add_argument('--pattern', choices=PATTERNS, default='original')
    a=p.parse_args()
    cfg=load();cfg['training'].update(device=a.device,dtype=a.dtype)
    cfg['model']['freeze_quantum']=a.mode=='frozen'
    cfg['model'].update(n_qubits=4 if a.pattern=='original' else 8,
                        n_layers=2,hidden=8,base_blocks=2,range_pattern=a.pattern)
    device,dtype=device_and_dtype(cfg['training'])
    torch.manual_seed(42)
    net=FlowNet(cfg,device,dtype)
    points=torch.tensor([[0.4,0.15,20.0],[0.7,0.25,30.0]],dtype=dtype,device=device)
    r=residual(net,points,cfg['problem']['geometry'])
    loss=r.square().mean();loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    x=points.detach().requires_grad_(True)
    out=net(x)
    grad=torch.autograd.grad(out.sum(),x,create_graph=True)[0]
    grad2=torch.autograd.grad(grad.sum(),x)[0]
    assert torch.isfinite(grad2).all()
    s=measure(net.quantum_layer)
    print('PASS',str(device),str(dtype),'loss',float(loss),'operator_size',s['operator_size'])

if __name__=='__main__':main()
