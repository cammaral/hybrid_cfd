#!/usr/bin/env python3
"""Evaluate exact Pauli operator size from saved BSE-derived QNN checkpoints."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from utils.scrambling import measure
from method.flow import FlowNet
from utils.config import write_json


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True,type=Path)
    ap.add_argument('--checkpoint',choices=['initial','final'],default='final')
    ap.add_argument('--readout',default='all')
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    cfg=json.loads((a.run/'config_used.json').read_text())
    if cfg['model']['method']!='HSWAP':raise ValueError('Classical model has no operator size')
    dtype=getattr(torch,cfg['training']['dtype'])
    net=FlowNet(cfg,torch.device('cpu'),dtype)
    weights=torch.load(a.run/f'{a.checkpoint}.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(weights,strict=True)
    result=measure(net.quantum_layer,a.readout)
    print(json.dumps(result,indent=2))
    if a.out:write_json(a.out,result)

if __name__=='__main__':main()
