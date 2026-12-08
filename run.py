#!/usr/bin/env python3
"""Single BSE-style entry point; original common.yaml + experiment.yaml."""
from __future__ import annotations
import argparse
from pathlib import Path
from utils.config import load
from optimize.trainer import train


def parser():
    ap=argparse.ArgumentParser()
    ap.add_argument('--common',default='configs/common.yaml')
    ap.add_argument('--config',default='configs/experiment.yaml')
    ap.add_argument('--extra',default=None)
    ap.add_argument('--method',choices=['MLP','HSWAP'])
    ap.add_argument('--pattern',choices=['original','brick','chain','lambda','hyperbolic','supercube'])
    ap.add_argument('--mode',choices=['frozen','trainable'])
    ap.add_argument('--width',type=int)
    ap.add_argument('--blocks',type=int)
    ap.add_argument('--layers',type=int)
    ap.add_argument('--qubits',type=int)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--steps',type=int)
    ap.add_argument('--points',type=int)
    ap.add_argument('--device',choices=['auto','cpu','cuda','mps'])
    ap.add_argument('--dtype',choices=['float32','float64'])
    ap.add_argument('--output',type=Path)
    ap.add_argument('--smoke',action='store_true')
    return ap


def make_config(a):
    cfg=load(a.common,a.config,a.extra)
    m=cfg['model']; t=cfg['training']
    if a.method:m['method']=a.method
    if a.pattern:m['range_pattern']=a.pattern
    if a.mode:m['freeze_quantum']=a.mode=='frozen'
    if a.width is not None:m['hidden']=a.width
    if a.blocks is not None:m['base_blocks']=a.blocks
    if a.layers is not None:m['n_layers']=a.layers
    if a.qubits is not None:m['n_qubits']=a.qubits
    if a.seed is not None:t['seed']=a.seed
    if a.steps is not None:t['steps']=a.steps
    if a.points is not None:cfg['data']['count_per_re']=a.points
    if a.device:t['device']=a.device
    if a.dtype:t['dtype']=a.dtype
    return cfg


def main(argv=None):
    a=parser().parse_args(argv)
    cfg=make_config(a)
    m=cfg['model']; t=cfg['training']
    label=('MLP' if m['method']=='MLP' else
           f"{m['range_pattern']}_{'frozen' if m['freeze_quantum'] else 'trainable'}_q{m['n_qubits']}_v{m['n_layers']}")
    out=a.output or Path('results')/f"{label}_h{m['hidden']}_b{m['base_blocks']}_s{t['seed']}"
    train(cfg,out,smoke=a.smoke)

if __name__=='__main__':main()
