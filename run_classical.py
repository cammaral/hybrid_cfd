#!/usr/bin/env python3
"""Unified classical PINN for cylinder flow: fixed Re or parametric in Re.

Use --smoke first, then a real CFD-backed train. Never tunes on held-out test.
"""
import argparse
import json
import os
import yaml
from pathlib import Path
from classical.train import make_run_config,run_classical,final_test

ROOT=Path(__file__).resolve().parent


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--common',type=Path,default=ROOT/'configs/common.yaml')
    a.add_argument('--config',type=Path,default=ROOT/'configs/classical.yaml')
    a.add_argument('--mode',choices=['fixed','parametric'],default='parametric')
    a.add_argument('--re',type=float,default=20.)
    a.add_argument('--extra',type=Path,help='YAML override for one ablation')
    a.add_argument('--selection',type=Path,help='Frozen selection manifest for final test')
    a.add_argument('--group',choices=['all','normalization','loss','sampling','architecture','optimizer','scheduler','data'])
    a.add_argument('--seeds',type=int,nargs='+')
    a.add_argument('--dry-run',action='store_true')
    a.add_argument('--output-root',type=Path)
    a.add_argument('--steps',type=int)
    a.add_argument('--lr',type=float)
    a.add_argument('--width',type=int)
    a.add_argument('--blocks',type=int)
    a.add_argument('--seed',type=int)
    a.add_argument('--interior',type=int)
    a.add_argument('--evaluate-every',type=int)
    a.add_argument('--device',choices=['auto','cpu','mps','cuda'])
    a.add_argument('--dtype',choices=['float32','float64'])
    a.add_argument('--output',type=Path)
    a.add_argument('--require-cfd',action='store_true',help='Fail before training if real CFD references are missing')
    a.add_argument('--resume',action='store_true',help='Resume same config/total step budget from checkpoint')
    a.add_argument('--smoke',action='store_true',help='Tiny physics-only software test; NOT a physical benchmark')
    a.add_argument('--final-test',type=Path,help='Evaluate held-out test of a completed run; no training')
    args=a.parse_args(argv)
    campaign=(yaml.safe_load(args.config.read_text()) or {}).get('campaign')
    if campaign or args.group:
        settings=dict(campaign or {});action=settings.pop('action','ablations')
        if action=='ablations':
            from classical.ablations import campaign_main
            for key in ('group','seeds','steps','device','dtype','output_root'):
                if getattr(args,key) is not None:settings[key]=getattr(args,key)
            for key in ('resume','smoke','dry_run'):
                if getattr(args,key):settings[key]=True
            arguments=[]
            for key,value in settings.items():
                flag='--'+key.replace('_','-')
                if isinstance(value,bool):
                    if value:arguments.append(flag)
                    elif key=='require_cfd':arguments.append('--no-require-cfd')
                else:arguments.extend([flag,*map(str,value if isinstance(value,list) else [value])])
            return campaign_main(arguments)
        if action=='analyze':
            from run_classical_summary import main as summary
            from run_classical_plot import main as plots
            root=str(settings.get('root','results/classical_ablations'))
            summary(['--root',root,'--output',str(settings.get('table',root+'/summary.csv'))])
            return plots(['--root',root,'--output',str(settings.get('figure',root+'/figures/loss.png'))])
        if action=='freeze_selection':
            from classical.reference import freeze_selection
            return freeze_selection(settings['runs'],settings['output'])
        if action=='final_test':
            if not settings['runs']:raise ValueError('Set campaign.runs to the frozen selected run paths')
            for folder in settings['runs']:
                print(json.dumps(final_test(folder,device_override=args.device or settings.get('device'),selection=settings['selection']),indent=2))
            return
        raise ValueError(f'Unknown classical campaign action: {action}')
    if args.final_test:
        print(json.dumps(final_test(args.final_test,device_override=args.device,selection=args.selection),indent=2));return
    cfg=make_run_config(args.common,args.config,mode=args.mode,re=args.re,
         steps=args.steps,lr=args.lr,width=args.width,blocks=args.blocks,seed=args.seed,
         device=args.device,dtype=args.dtype,interior=args.interior,
         evaluate_every=args.evaluate_every,extra=args.extra)
    if args.smoke:
        if args.resume or args.require_cfd:raise ValueError('--smoke does not support --resume/--require-cfd')
        cfg['training'].update(steps=2,log_every=1,checkpoint_every=1,evaluate_every=0,
                               evaluate_physics=True)
        cfg['sampling'].update(interior=8,inlet=8,outlet=8,walls=8,cylinder=8,resample_every=0)
        cfg['data']['count_per_re']=0
    t=cfg['training'];m=cfg['model']
    label=f'{args.mode}'+(f'_re{args.re:g}' if args.mode=='fixed' else f'_re{cfg["problem"]["reynolds"]["range"][0]:g}to{cfg["problem"]["reynolds"]["range"][1]:g}')
    label+=f'_h{m["hidden"]}_d{m["base_blocks"]}_lr{t["learning_rate"]:g}_s{t["seed"]}'
    from classical.ablations import identity
    label+='_'+identity(cfg)
    if args.smoke:label='smoke_'+label
    folder=(args.output or ROOT/'results'/'classical'/label).resolve()
    run_classical(cfg,folder,resume=args.resume,require_cfd=args.require_cfd)


if __name__=='__main__':main()
