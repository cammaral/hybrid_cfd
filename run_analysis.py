#!/usr/bin/env python3
"""Study: initial scrambling vs optimization, frozen/trainable, 3 seeds.

Writes complete-data tables, explicit seed aggregation, and figures. Treat
correlation as descriptive, not causal; use CFD validation as primary metric.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr,spearmanr


def read_runs(root):
    result=[]
    for mp in sorted(root.rglob('metrics.json')):
        try:
            mt=json.loads(mp.read_text()); cfg=json.loads((mp.parent/'config_used.json').read_text())
        except (ValueError,OSError,KeyError):continue
        if mt.get('status')!='completed':continue
        m=cfg['model']; t=cfg['training']
        initial=mt.get('scrambling_initial') or {}; final=mt.get('scrambling_final') or {}
        entry=dict(run=str(mp.parent), method=m['method'],seed=int(t['seed']),
                   width=int(m['hidden']),depth=int(m['base_blocks']),
                   layers=int(m['n_layers']),pattern=m['range_pattern'],
                   mode='frozen' if m.get('freeze_quantum',False) else 'trainable',
                   loss_final=mt.get('loss_final'),
                   scrambling_initial=initial.get('operator_size',np.nan),
                   scrambling_final=final.get('operator_size',np.nan),
                   seconds=mt.get('seconds',np.nan),
                   parameters=mt.get('parameter_count',{}).get('trainable',np.nan))
        for split in ('validation','test'):
            for field in ('u','v','p'):
                values=[item['relative_l2'][field] for item in mt.get(split,{}).values()
                        if isinstance(item,dict) and item.get('available')]
                entry[f'{split}_{field}']=100*float(np.mean(values)) if values else np.nan
                vals=[item['nrmse'][field] for item in mt.get(split,{}).values()
                      if isinstance(item,dict) and item.get('available')]
                entry[f'{split}_{field}_nrmse']=float(np.mean(vals)) if vals else np.nan
        result.append(entry)
    return pd.DataFrame(result)


def correlations(df):
    rows=[]
    hy=df[(df.method=='HSWAP') & df.scrambling_initial.notna()].copy()
    for (nl,mode), grp in hy.groupby(['layers','mode']):
        # Aggregate over seeds before correlating the 6 distinct architecture patterns.
        agg=grp.groupby('pattern',as_index=False)[
            ['scrambling_initial','loss_final','validation_u','validation_v','validation_p']].mean()
        for y in ['loss_final','validation_u','validation_v','validation_p']:
            a=agg[['scrambling_initial',y]].dropna()
            if len(a)>=3 and a.scrambling_initial.nunique()>=3 and a[y].nunique()>=3:
                r,p=pearsonr(a.scrambling_initial,a[y])
                s,sp=spearmanr(a.scrambling_initial,a[y])
                rows.append(dict(layers=nl,mode=mode,metric=y,n_patterns=len(a),
                                 pearson=r,pearson_p=p,spearman=s,spearman_p=sp))
    return pd.DataFrame(rows)


def paired(df):
    hy=df[df.method=='HSWAP'].copy()
    f=hy[hy['mode']=='frozen'];t=hy[hy['mode']=='trainable']
    keys=['pattern','layers','seed','width','depth']
    a=pd.merge(f,t,on=keys,suffixes=('_frozen','_trainable'))
    for var in ('loss_final','scrambling_final','validation_u','validation_v','validation_p'):
        a[f'delta_{var}']=a[f'{var}_trainable']-a[f'{var}_frozen']
    return a


def plot_scatter(df,cor,out):
    hy=df[(df.method=='HSWAP') & df.scrambling_initial.notna()].copy()
    if hy.empty:return
    layers=sorted(hy.layers.unique())
    fig,axs=plt.subplots(len(layers),2,figsize=(13,4.7*len(layers)),squeeze=False,sharex=True,sharey=True)
    palette={p:plt.cm.tab10(i%10) for i,p in enumerate(sorted(hy.pattern.dropna().unique()))}
    for i,L in enumerate(layers):
        for j,mode in enumerate(('frozen','trainable')):
            ax=axs[i,j];g=hy[(hy.layers==L)&(hy['mode']==mode)]
            ag=g.groupby('pattern',as_index=False)[['scrambling_initial','loss_final']].mean()
            for _,r in g.iterrows():
                ax.scatter(r.scrambling_initial,r.loss_final,c=[palette[r.pattern]],s=26,alpha=.22)
            for _,r in ag.iterrows():
                ax.scatter(r.scrambling_initial,r.loss_final,c=[palette[r.pattern]],s=95,edgecolors='black',linewidths=.5)
                ax.annotate(r.pattern,(r.scrambling_initial,r.loss_final),xytext=(5,5),textcoords='offset points',fontsize=8)
            corr=cor[(cor.layers==L)&(cor['mode']==mode)&(cor.metric=='loss_final')] if not cor.empty else pd.DataFrame()
            if not corr.empty:
                row=corr.iloc[0]
                ax.text(.02,.03,f"Pearson = {row.pearson:.2f}\nSpearman = {row.spearman:.2f}\n{row.n_patterns} patterns",
                        transform=ax.transAxes,fontsize=9,va='bottom',
                        bbox=dict(facecolor='white',edgecolor='gray',alpha=.9))
            ax.set_title(f'{mode.capitalize()} | V={L} | seeds: {g.seed.nunique()}')
            ax.grid(alpha=.2)
            if i==len(layers)-1:ax.set_xlabel('Initial operator size — mean across Z readouts')
            if j==0:ax.set_ylabel('Final physics-informed training loss')
    fig.suptitle('Scrambling inicial × loss final (pontos claros = seeds; escuros = média)',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(out/'scrambling_vs_loss.pdf',bbox_inches='tight');plt.close(fig)


def plot_loss_curves(df,out):
    hy=df[df.method=='HSWAP']
    if hy.empty:return
    groups=sorted(hy.layers.unique())
    fig,axs=plt.subplots(len(groups),2,figsize=(13,4*len(groups)),squeeze=False,sharex=True)
    palette={p:plt.cm.tab10(i%10) for i,p in enumerate(sorted(hy.pattern.dropna().unique()))}
    for i,L in enumerate(groups):
        for j,mode in enumerate(('frozen','trainable')):
            ax=axs[i,j];grp=hy[(hy.layers==L)&(hy['mode']==mode)]
            for pat,sub in grp.groupby('pattern'):
                cols=[]
                for _,r in sub.iterrows():
                    hist=Path(r.run)/'history.csv'
                    if not hist.exists():continue
                    h=pd.read_csv(hist).dropna(subset=['step','total'])
                    cols.append(h.set_index('step')['total'].rename(int(r.seed)))
                if cols:
                    joined=pd.concat(cols,axis=1)
                    avg=joined.mean(axis=1)
                    std=joined.std(axis=1).fillna(0)
                    ax.plot(avg.index,avg.values,label=pat,c=palette[pat])
                    ax.fill_between(avg.index,np.maximum(avg-std,1e-12),avg+std,alpha=.12,color=palette[pat])
            ax.set_title(f'{mode.capitalize()} | V={L}')
            ax.set_yscale('log');ax.grid(alpha=.2)
            if j==0:ax.set_ylabel('Training loss (mean ± SD)')
            if i==len(groups)-1:ax.set_xlabel('Training step')
            if i==0 and j==1:ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'loss_curves.pdf',bbox_inches='tight');plt.close(fig)


def plot_errors(df,out):
    hy=df[df.method=='HSWAP']
    if hy.empty:return
    for layer in sorted(hy.layers.unique()):
        part=hy[hy.layers==layer]
        patterns=sorted(part.pattern.unique()); modes=['frozen','trainable']
        fig,axes=plt.subplots(1,3,figsize=(17,5.5))
        for ax,field in zip(axes,('u','v','p')):
            groups=[];labels=[]
            for pat in patterns:
                for mode in modes:
                    vals=part[(part.pattern==pat)&(part['mode']==mode)][f'validation_{field}'].dropna().values
                    groups.append(vals);labels.append(f'{pat}\n{mode[:2]}')
            for j,arr in enumerate(groups):
                if len(arr):
                    ax.boxplot([arr],positions=[j+1],widths=.6)
                    ax.scatter(np.full(len(arr),j+1),arr,color='black',s=20,alpha=.6,zorder=3)
            ax.set_xticks(range(1,len(groups)+1),labels,rotation=55,ha='right',fontsize=8)
            ax.set_title(f'{field} — validation');ax.set_ylabel('Relative L2 error (%)');ax.grid(axis='y',alpha=.2)
        fig.suptitle(f'Steady cylinder | CFD errors | V={layer}')
        fig.tight_layout();fig.savefig(out/f'validation_L{layer}.pdf',bbox_inches='tight');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('results/study'))
    p.add_argument('--out',type=Path,default=Path('results/analysis'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    df=read_runs(a.root)
    if df.empty:
        print('No completed runs found at',a.root);return
    df.to_csv(a.out/'runs.csv',index=False)
    cor=correlations(df); cor.to_csv(a.out/'correlations.csv',index=False)
    pairs=paired(df); pairs.to_csv(a.out/'paired_frozen_trainable.csv',index=False)
    plot_scatter(df,cor,a.out);plot_loss_curves(df,a.out);plot_errors(df,a.out)
    print('Runs:',len(df),'Paired:',len(pairs),'Correlations:',len(cor))
    print('Saved:',a.out)
    if not cor.empty:print(cor.to_string(index=False))

if __name__=='__main__':main()
