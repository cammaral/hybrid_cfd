"""Reproducible geometry and Reynolds collocation; excludes the cylinder solid."""
from __future__ import annotations
import numpy as np
import torch

REGIONS = ('interior', 'inlet', 'outlet', 'walls', 'cylinder')


def points(n, region, problem, rng, spatial='uniform'):
    g = problem['geometry']; re_cfg = problem['reynolds']
    L,H = g['length'], g['height']; cx,cy = g['center_x'],g['center_y']; D=g['diameter'];rad=D/2
    if n <= 0:
        raise ValueError(f'sampling {region} must have positive count')
    if region == 'interior':
        chunks=[]; remaining=n
        while remaining:
            test=rng.uniform([0,0],[L,H],size=(max(64,remaining*2),2))
            test=test[((test[:,0]-cx)**2+(test[:,1]-cy)**2)>=rad**2]
            chosen=test[:remaining]
            chunks.append(chosen); remaining-=len(chosen)
        xy=np.concatenate(chunks)
        if spatial=='focused':
            # Same point budget: 50% uniform, 25% annular, 25% near wake.
            nc=n//4; nw=n//4
            angle=rng.uniform(0,2*np.pi,nc)
            radius=np.sqrt(rng.uniform(rad**2,(1.8*rad)**2,nc))
            xy[:nc]=np.column_stack((cx+radius*np.cos(angle),cy+radius*np.sin(angle)))
            xy[nc:nc+nw]=rng.uniform([cx+rad,max(0,cy-D)],
                                    [min(L,cx+8*D),min(H,cy+D)],size=(nw,2))
        elif spatial not in ('uniform','residual_adaptive'):
            raise ValueError('spatial must be uniform, focused or residual_adaptive')
    elif region == 'inlet':
        xy=np.column_stack((np.zeros(n),rng.uniform(0,H,n)))
    elif region == 'outlet':
        xy=np.column_stack((np.full(n,L),rng.uniform(0,H,n)))
    elif region == 'walls':
        xy=np.column_stack((rng.uniform(0,L,n),rng.choice([0.0,H],size=n)))
    elif region == 'cylinder':
        a=rng.uniform(0,2*np.pi,n)
        xy=np.column_stack((cx+rad*np.cos(a),cy+rad*np.sin(a)))
    else:
        raise ValueError(f'unknown sampling region: {region}')
    if re_cfg.get('collocation', 'train_discrete') == 'train_discrete':
        Re=rng.choice(np.asarray(re_cfg['cfd_train'],dtype=float),size=n)
    elif re_cfg['collocation'] == 'uniform':
        Re=rng.uniform(*re_cfg['range'],size=n)
    else:
        raise ValueError('reynolds.collocation: train_discrete or uniform')
    return np.column_stack((xy,Re))


def sample_bundle(cfg, seed, device, dtype):
    rng=np.random.default_rng(seed)
    p=cfg['problem']; s=cfg['sampling']
    return {
        k: torch.tensor(points(int(s[k]),k,p,rng,s.get('spatial','uniform')), device=device, dtype=dtype)
        for k in REGIONS
    }
