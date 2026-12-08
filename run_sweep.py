#!/usr/bin/env python3
"""One configuration file, reproducible hybrid and classical grids, no N YAMLs."""
from __future__ import annotations
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json,subprocess,sys
from utils.config import load


def is_complete(out):
    try:
        r=json.loads((out/'metrics.json').read_text())
        return r['status']=='completed' and (out/'final.pt').is_file() and (out/'history.csv').is_file()
    except (KeyError,ValueError,OSError):return False


def main():
    a=ArgumentParser()
    a.add_argument('--study',choices=['hybrid','classical'],required=True)
    a.add_argument('--common',default='configs/common.yaml')
    a.add_argument('--config',default='configs/experiment.yaml')
    a.add_argument('--steps',type=int)
    a.add_argument('--device',choices=['auto','cpu','cuda','mps'])
    a.add_argument('--dtype',choices=['float32','float64'])
    a.add_argument('--output-root',default='results/study')
    a.add_argument('--dry-run',action='store_true')
    args=a.parse_args()
    cfg=load(args.common,args.config)
    c=cfg['controls']; base=Path(args.output_root); seedlist=c['seeds']
    if args.study=='classical':
        grid=((w,b,s) for w,b,s in product(c['classical_widths'],c['classical_depths'],seedlist))
    else:
        grid=((pat,lyr,mode,s) for pat,lyr,mode,s in product(
            c['range_patterns'],c['layers'],c['modes'],seedlist))
    for setting in grid:
        if args.study=='classical':
            w,b,seed=setting
            name=f'classical_h{w}_b{b}_s{seed}'
            extra=['--method','MLP','--width',str(w),'--blocks',str(b),'--seed',str(seed)]
        else:
            pat,lyr,mode,seed=setting
            name=f'hybrid_{pat}_v{lyr}_{mode}_s{seed}'
            extra=['--method','HSWAP','--pattern',pat,'--layers',str(lyr),
                   '--mode',mode,'--seed',str(seed)]
        out=base/args.study/name
        if is_complete(out):
            print('SKIP completed:',out,flush=True);continue
        if out.exists():
            raise RuntimeError(f'Partial or foreign run: {out}. Move aside before retrying.')
        cmd=[sys.executable,'run.py','--common',args.common,'--config',args.config,
             '--output',str(out),*extra]
        if args.steps is not None:cmd+=['--steps',str(args.steps)]
        if args.device:cmd+=['--device',args.device]
        if args.dtype:cmd+=['--dtype',args.dtype]
        print('RUN:', ' '.join(cmd),flush=True)
        if not args.dry_run:subprocess.run(cmd,check=True)

if __name__=='__main__':main()
