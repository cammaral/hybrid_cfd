"""Reproducible geometry and Reynolds collocation; excludes the cylinder solid."""
from __future__ import annotations
import numpy as np
import torch

REGIONS = ('interior', 'inlet', 'outlet', 'walls', 'cylinder')


def points(n, region, problem, rng):
    g = problem['geometry']; re_cfg = problem['reynolds']
    L,H = g['length'], g['height']; cx,cy = g['center_x'],g['center_y']; rad=g['diameter']/2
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
        k: torch.tensor(points(int(s[k]),k,p,rng), device=device, dtype=dtype)
        for k in REGIONS
    }
