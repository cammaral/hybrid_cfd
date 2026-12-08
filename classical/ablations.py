"""Configuration-based one-factor ablations; no Cartesian architecture search."""
import argparse
import time
import hashlib
import json
from pathlib import Path

from classical.train import make_run_config, run_classical
from utils.config import validate, write_json

GROUPS=('normalization','loss','sampling','architecture','optimizer','data')


def identity(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]


def configurations(group, seeds, steps, device, dtype='float32', smoke=False, variants=None, stage=None):
    paths=sorted(Path('configs/ablations',group).glob('*.yaml'))
    if not paths: raise ValueError(f'No ablations for {group}')
    for path in paths:
        if variants and path.stem not in variants: continue
        for seed in seeds:
            cfg=make_run_config('configs/common.yaml','configs/classical.yaml',mode='parametric',
                                extra=path,steps=steps,seed=seed,device=device,dtype=dtype)
            cfg['experiment'].update(ablation_group=group,variant=path.stem,
                                     protocol='re10to50_v1',stage='smoke' if smoke else (stage or ('confirmation' if steps>=10000 else 'screening')))
            if smoke:
                cfg['training'].update(steps=2,checkpoint_every=1,evaluate_every=1)
                cfg['sampling'].update(interior=8,inlet=8,outlet=8,walls=8,cylinder=8,
                                       resample_every=1,adaptive_every=1)
                cfg['training']['loss_balance']['every']=1
                if cfg['training'].get('lbfgs_steps'): cfg['training']['lbfgs_steps']=1
            yield path.stem,validate(cfg)




def campaign_main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=[*GROUPS,'all'],required=True)
    p.add_argument('--variants',nargs='+')
    p.add_argument('--stage',choices=['pilot','screening','confirmation','final'])
    p.add_argument('--require-cfd',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--steps',type=int,default=2500)
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--dtype',choices=['float32','float64'],default='float32')
    p.add_argument('--output-root',type=Path,default=Path('results/classical_ablations'))
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args(argv);rows=[];bad=False
    groups=GROUPS if a.group=='all' else [a.group]
    for group in groups:
        count=0
        for variant,cfg in configurations(group,a.seeds,a.steps,a.device,a.dtype,a.smoke,a.variants,a.stage):
            count+=1
            out=a.output_root/group/variant/f's{cfg["training"]["seed"]}_{identity(cfg)}'
            print('PLAN' if a.dry_run else 'RUN',out,flush=True)
            if a.dry_run:continue
            t0=time.perf_counter()
            try:
                if out.exists():
                    stored=json.loads((out/'config_used.json').read_text())
                    if stored!=cfg:raise ValueError('Run configuration mismatch')
                    if not a.resume:raise FileExistsError('Use --resume for an existing run')
                metrics=run_classical(cfg,out,resume=a.resume and out.exists(),require_cfd=a.require_cfd and not a.smoke)
                rows.append({'run':str(out),'status':metrics['status'],'seconds':time.perf_counter()-t0})
            except Exception as e:
                bad=True;rows.append({'run':str(out),'status':'blocked_or_failed','error':str(e)})
                print('BLOCKED/FAILED',out,e,flush=True)
        if not count:raise ValueError(f'No requested variants found in {group}')
    if not a.dry_run:
        a.output_root.mkdir(parents=True,exist_ok=True)
        report=a.output_root/f'campaign_{time.time_ns()}.json'
        write_json(report,{'runs':rows})
    if bad:raise SystemExit(1)

