"""OpenFOAM NPZ snapshots. CFD is validation-only by default (count_per_re=0)."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import numpy as np
import torch


def path_for(folder, re):
    return Path(folder) / f're{re:g}.npz'


def verify_provenance(path, geometry=None):
    path=Path(path)
    sidecar=path.with_suffix('.npz.sha256')
    if not sidecar.is_file() or sidecar.read_text().strip()!=hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f'{path}: missing/mismatched reference SHA256')
    with np.load(path,allow_pickle=False) as a:
        if 'provenance' not in a:raise ValueError(f'{path}: missing physical provenance')
        meta=json.loads(str(a['provenance']))
    if meta.get('approved') is not True or meta.get('pressure')!='kinematic' or not meta.get('source_hashes'):
        raise ValueError(f'{path}: not an approved kinematic-pressure reference')
    if geometry is not None and meta.get('geometry')!=geometry:
        raise ValueError(f'{path}: CFD geometry/velocity does not match PINN configuration')
    return meta


def load_snapshot(folder, re):
    p = path_for(folder, re)
    if not p.exists():
        raise FileNotFoundError(f'{p} missing. Export converged CFD first or use physics-only without validation.')
    with np.load(p) as raw:
        xx = np.asarray(raw['x'],dtype=float)
        yy = np.asarray(raw['y'],dtype=float)
        vols = np.asarray(raw['vol'],dtype=float).reshape(-1)
    if xx.ndim != 2 or xx.shape[1] != 3 or yy.shape != (len(xx),3):
        raise ValueError(f'{p}: expected x[N,3], y[N,3]')
    if len(vols)!=len(xx) or np.any(vols<=0):
        raise ValueError(f'{p}: cell volumes invalid')
    if not len(xx) or not all(np.isfinite(a).all() for a in (xx,yy,vols)):
        raise ValueError(f'{p}: empty or nonfinite CFD arrays')
    if not np.allclose(xx[:,2],float(re)):
        raise ValueError(f'{p}: Reynolds column mismatch')
    return xx,yy,vols


def training_data(cfg):
    n=cfg['data']['count_per_re']
    if n==0:
        return None
    folder=cfg['data']['directory']; res=cfg['problem']['reynolds']['cfd_train']
    rng=np.random.default_rng(cfg['data']['seed'])
    xs=[];ys=[]
    for re in res:
        x,y,_=load_snapshot(folder,re)
        if n!='all':
            if not isinstance(n,int) or n>len(x) or n<0:
                raise ValueError('Invalid count_per_re')
            indices=rng.permutation(len(x))[:n]
            x,y=x[indices],y[indices]
        xs.append(x);ys.append(y)
    return np.concatenate(xs),np.concatenate(ys)


def evaluate(net, folder, reynolds, device, dtype, batch_size=256):
    results={}
    scales=np.array([net.geometry['mean_velocity']]*2+[net.geometry['mean_velocity']**2])
    for Re in reynolds:
        file=path_for(folder,Re)
        if not file.exists():
            results[f'{Re:g}']={'available':False,'missing_file':str(file)}
            continue
        x,y,vol=load_snapshot(folder,Re)
        predictions=[]
        with torch.no_grad():
            for start in range(0,len(x),batch_size):
                xx=torch.as_tensor(x[start:start+batch_size],device=device,dtype=dtype)
                predictions.append(net(xx).detach().cpu().numpy())
        pred=np.concatenate(predictions)
        vol=vol/vol.sum()
        # Pressure gauge: OpenFOAM p and PINN p can differ by an additive constant.
        pred_aligned=pred.copy()
        offset=np.sum((pred[:,2]-y[:,2])*vol)
        pred_aligned[:,2]-=offset
        mse=np.sum(vol[:,None]*(pred_aligned-y)**2,axis=0)
        ref=np.sum(vol[:,None]*y**2,axis=0)
        # Gauge invariant pressure reference: compare to the centered CFD field.
        ref[2]=np.sum(vol*(y[:,2]-np.sum(vol*y[:,2]))**2)
        rel=np.sqrt(mse/np.maximum(ref,1e-20))
        nrmse=np.sqrt(mse)/scales
        results[f'{Re:g}']={
            'available':True, 'n':len(x),
            'relative_l2':dict(zip(('u','v','p'),map(float,rel))),
            'nrmse':dict(zip(('u','v','p'),map(float,nrmse))),
            'pressure_gauge_offset':float(offset),
            'pressure_relative_l2_raw':float(np.sqrt(
                np.sum(vol*(pred[:,2]-y[:,2])**2)
                / max(np.sum(vol*y[:,2]**2),1e-20)))
        }
    return results
