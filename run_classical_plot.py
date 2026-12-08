#!/usr/bin/env python3
"""Matched-budget figures from training/validation; never open held-out metrics."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from classical.analysis import runs,protocol


def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=240);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/classical_ablations'))
    p.add_argument('--output',type=Path,default=Path('results/classical_ablations/figures/loss.png'))
    a=p.parse_args(argv);groups=defaultdict(list)
    for folder,c,m in runs(a.root):
        e=c.get('experiment',{});t=c['training']
        key=(e.get('ablation_group','manual'),protocol(c),e.get('stage','unspecified'),
             m['runtime']['device'],m['runtime']['dtype'])
        key=(*key,f"lbfgs{t.get('lbfgs_steps',0)}")
        groups[key].append((folder,c,m))
    if not groups:raise FileNotFoundError(f'No completed classical runs under {a.root}')
    a.output.parent.mkdir(parents=True,exist_ok=True);manifest=[]
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2,'savefig.bbox':'tight'})
    for index,(key,items) in enumerate(groups.items()):
        stem=a.output.stem if len(groups)==1 else f'{a.output.stem}_{index}_{key[0]}'
        base=a.output.parent/stem
        fig,ax=plt.subplots(figsize=(8,4.5));comp,axs=plt.subplots(2,5,figsize=(15,6),sharex=True)
        terms=('pde_u','pde_v','continuity','inlet','outlet','walls','cylinder','data_u','data_v','data_p')
        validation,vax=plt.subplots(figsize=(8,4.5));has_validation=False
        for folder,c,m in items:
            label=f"{c.get('experiment',{}).get('variant',folder.name)} s{c['training']['seed']}"
            with (folder/'history.csv').open() as f:rows=list(csv.DictReader(f))
            steps=[int(r['step']) for r in rows]
            ax.plot(steps,[float(r['total']) for r in rows],label=label,lw=1)
            for k,axis in zip(terms,axs.flat):
                vals=[float(r[k]) if r.get(k) else np.nan for r in rows]
                axis.plot(steps,vals,lw=.8,alpha=.8);axis.set_title(k);axis.set_yscale('log')
            vh=folder/'validation_history.jsonl'
            if vh.exists():
                vr=[json.loads(line) for line in vh.read_text().splitlines()]
                if vr:
                    has_validation=True;vax.plot([v['step'] for v in vr],[v['score'] for v in vr],label=label)
        ax.set(xlabel='Adam step',ylabel='Training objective',yscale='log',title=' / '.join(key))
        if len(items)<=12:ax.legend(fontsize=6)
        save(fig,base.with_suffix('.png'));save(comp,base.with_name(base.name+'_components').with_suffix('.png'))
        if has_validation:
            vax.set(xlabel='Optimization step',ylabel='Validation dimensionless volume MSE',yscale='log')
            if len(items)<=12:vax.legend(fontsize=6)
            save(validation,base.with_name(base.name+'_validation').with_suffix('.png'))
        else:plt.close(validation)
        valid=[(folder,c,m) for folder,c,m in items if m['has_complete_validation_cfd']]
        if valid:
            fig,ax=plt.subplots(figsize=(7,4.5));byre,baxs=plt.subplots(1,3,figsize=(12,4))
            boxes=defaultdict(list)
            for folder,c,m in valid:
                name=c.get('experiment',{}).get('variant',folder.name)
                ax.scatter(m['training_seconds'],m['validation']['score'],label=name)
                boxes[name].append(m['validation']['score'])
                rv=m['validation']['by_reynolds'];re=sorted(map(float,rv))
                for v,axis in zip(('u','v','p'),baxs):
                    axis.plot(re,[rv[f'{r:g}']['nrmse'][v] for r in re],marker='.',label=name)
                    axis.set(xlabel='Validation Reynolds',ylabel=f'{v} NRMSE')
            ax.set(xlabel='Training seconds',ylabel='Validation score',yscale='log')
            save(fig,base.with_name(base.name+'_cost_accuracy').with_suffix('.png'))
            save(byre,base.with_name(base.name+'_by_re').with_suffix('.png'))
            fig,ax=plt.subplots(figsize=(8,4.5));ax.boxplot(list(boxes.values()),tick_labels=list(boxes))
            ax.set(ylabel='Validation score',yscale='log');ax.tick_params(axis='x',rotation=35)
            save(fig,base.with_name(base.name+'_seed_boxplots').with_suffix('.png'))
        manifest.append({'group_key':key,'runs':[str(x[0]) for x in items],
                         'validation_available':has_validation,'prefix':str(base)})
    (a.output.parent/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Saved figure groups:',len(groups),'in',a.output.parent)

if __name__=='__main__':main()
