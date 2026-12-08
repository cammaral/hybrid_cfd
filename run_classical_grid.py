#!/usr/bin/env python3
"""Legacy width/depth/LR grid with full config identities; prefer staged ablations."""
import argparse
from itertools import product
import json
from pathlib import Path
from classical.ablations import identity
from classical.train import make_run_config,run_classical

ROOT=Path(__file__).resolve().parent


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--mode',choices=['fixed','parametric'],default='parametric')
    a.add_argument('--re',type=float,default=20)
    a.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    a.add_argument('--widths',nargs='+',type=int,default=[32,64])
    a.add_argument('--blocks',nargs='+',type=int,default=[3,4])
    a.add_argument('--lrs',nargs='+',type=float,default=[1e-4,3e-4,1e-3])
    a.add_argument('--steps',type=int,default=10000)
    a.add_argument('--extra',type=Path)
    a.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    a.add_argument('--require-cfd',action='store_true')
    a.add_argument('--resume',action='store_true')
    a.add_argument('--dry-run',action='store_true')
    a.add_argument('--output-root',type=Path,default=ROOT/'results/classical_grid')
    args=a.parse_args();count=0
    for width,depth,lr,seed in product(args.widths,args.blocks,args.lrs,args.seeds):
        cfg=make_run_config(ROOT/'configs/common.yaml',ROOT/'configs/classical.yaml',
                            mode=args.mode,re=args.re,steps=args.steps,lr=lr,width=width,
                            blocks=depth,seed=seed,device=args.device,extra=args.extra)
        lo,hi=cfg['problem']['reynolds']['range']
        label=f're{args.re:g}' if args.mode=='fixed' else f're{lo:g}to{hi:g}'
        out=args.output_root/f'{args.mode}_{label}_h{width}_b{depth}_lr{lr:g}_s{seed}_{identity(cfg)}'
        if out.exists():
            stored=json.loads((out/'config_used.json').read_text())
            if cfg!=stored:raise ValueError(f'Configuration mismatch: {out}')
            if not args.resume:raise FileExistsError(f'{out}: use --resume')
        print('PLAN' if args.dry_run else 'RUN',out,flush=True)
        if not args.dry_run:run_classical(cfg,out,resume=args.resume and out.exists(),require_cfd=args.require_cfd)
        count+=1
    print('Planned/executed:',count)

if __name__=='__main__':main()
