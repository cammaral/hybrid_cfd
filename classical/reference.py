"""CFD reference for the unified classical pipeline.

Only accepts real exported OpenFOAM snapshots in data/cfd/re*.npz.
For a fixed-Re experiment, spatial splits are deterministic (train/val/test).
For parametric experiments, Re groups are disjoint by configuration.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import torch
from utils.reference import load_snapshot, path_for, verify_provenance


def split_indices(n: int, seed: int, val_fraction: float = .1, test_fraction: float = .2):
    if n < 3 or val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Invalid cell count or split fractions")
    perm = np.random.default_rng(int(seed)).permutation(n)
    nv = max(1, int(n * val_fraction))
    nt = max(1, int(n * test_fraction))
    return {'train': perm[nv+nt:], 'validation': perm[:nv], 'test': perm[nv:nv+nt]}


def reference_hash(folder, res):
    result = {}
    for re in res:
        path = path_for(folder, re)
        if not path.is_file():
            result[f'{re:g}'] = None
            continue
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        result[f'{re:g}'] = digest.hexdigest()
    return result


def get_training_data(cfg, fixed_re, device, dtype):
    count = cfg['data']['count_per_re']
    if count == 0:
        return None
    rng = np.random.default_rng(cfg['data']['seed'])
    xs, ys = [], []
    for re in cfg['problem']['reynolds']['cfd_train']:
        if cfg['data'].get('require_approved',False):
            verify_provenance(path_for(cfg['data']['directory'],re),cfg['problem']['geometry'])
        x, y, _ = load_snapshot(cfg['data']['directory'], re)
        if fixed_re:
            train_idx = split_indices(len(x), cfg['data']['seed'])['train']
        else:
            train_idx = np.arange(len(x))
        if count == 'all':
            chosen = train_idx
        else:
            if type(count) is not int or count < 0 or count > len(train_idx):
                raise ValueError('count_per_re exceeds available training indices')
            chosen = rng.permutation(train_idx)[:count]
        xs.append(x[chosen]); ys.append(y[chosen])
    return tuple(torch.as_tensor(v, device=device, dtype=dtype)
                 for v in (np.concatenate(xs), np.concatenate(ys)))


def evaluate_reference(net, cfg, res, device, dtype, *, split='validation', fixed_re=False,
                       strict=False, batch_size=512):
    """Returns per-Re metrics and a selection score. Missing reference != zero error."""
    folder = cfg['data']['directory']
    U = cfg['problem']['geometry']['mean_velocity']
    scales = np.array([U, U, U*U], dtype=float)
    result = {}
    scores = []
    for re in res:
        p = path_for(folder, re)
        key = f'{re:g}'
        if not p.is_file():
            if strict:
                raise FileNotFoundError(f'Missing real CFD reference: {p}')
            result[key] = {'available': False, 'missing_file': str(p)}
            continue
        x, y, vol = load_snapshot(folder, re)
        if cfg['data'].get('require_approved',False):
            verify_provenance(p,cfg['problem']['geometry'])
        if fixed_re:
            idx = split_indices(len(x), cfg['data']['seed'])[split]
            x, y, vol = x[idx], y[idx], vol[idx]
        predictions = []
        with torch.no_grad():
            for k in range(0, len(x), batch_size):
                xx = torch.as_tensor(x[k:k+batch_size], device=device, dtype=dtype)
                predictions.append(net(xx).detach().cpu().numpy())
        pred = np.concatenate(predictions)
        if not np.isfinite(pred).all():
            raise FloatingPointError(f'Nonfinite CFD evaluation prediction Re={re}')
        w = vol / vol.sum()
        raw_err = pred-y
        offset = float(np.sum(w * raw_err[:, 2]))
        aligned = raw_err.copy()
        aligned[:, 2] -= offset
        mse = np.sum(w[:, None] * aligned**2, axis=0)
        raw_mse = np.sum(w[:, None] * raw_err**2, axis=0)
        ref = np.sum(w[:, None] * y**2, axis=0)
        ref[2] = np.sum(w * (y[:, 2]-np.sum(w*y[:, 2]))**2)
        normalized_mse = mse / scales**2
        score = float(np.mean(normalized_mse))
        scores.append(score)
        result[key] = {
            'available': True, 'n': int(len(x)), 'score': score,
            'nrmse': dict(zip(('u','v','p'), np.sqrt(normalized_mse).tolist())),
            'relative_l2': dict(zip(('u','v','p'), np.sqrt(mse / np.maximum(ref, 1e-20)).tolist())),
            'mse_physical': dict(zip(('u','v','p'), mse.tolist())),
            'pressure_gauge_offset': offset,
            'pressure_raw_rmse': float(np.sqrt(raw_mse[2])),
        }
        g=cfg['problem']['geometry'];D=g['diameter']
        wake=(x[:,0]>=g['center_x']+D/2)&(x[:,0]<=g['center_x']+8*D)&(np.abs(x[:,1]-g['center_y'])<=D)
        result[key]['wake']={'n':int(wake.sum()),'nrmse':None}
        if wake.any():
            mw=np.average(aligned[wake]**2,weights=vol[wake],axis=0)
            result[key]['wake']['nrmse']=dict(zip(('u','v','p'),(np.sqrt(mw)/scales).tolist()))
    return {'by_reynolds': result, 'score': float(np.mean(scores)) if scores else None,
            'available_count': len(scores), 'requested_count': len(res), 'split': split,
            'fixed_re_spatial_split': bool(fixed_re)}


def freeze_selection(folders,destination):
    import json
    if not folders:raise ValueError('Select validated run paths in campaign.runs before freezing selection')
    from types import SimpleNamespace
    a=SimpleNamespace(runs=[Path(p) for p in folders],output=Path(destination));runs={}
    for out in a.runs:
        m=json.loads((out/'metrics.json').read_text());cfg=json.loads((out/'config_used.json').read_text())
        if not m.get('has_complete_validation_cfd') or m['status']!='completed':
            raise ValueError(f'{out}: complete approved validation required before selection')
        if cfg['experiment']['classical_mode']!='parametric':raise ValueError('Expected parametric model')
        runs[str(out.resolve())]={'weights_sha256':hashlib.sha256((out/'final.pt').read_bytes()).hexdigest(),
                                 'config_sha256':hashlib.sha256((out/'config_used.json').read_bytes()).hexdigest(),
                                 'validation_score':m['validation']['score'],
                                 'reference_hashes':m['reference_hashes']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump({'protocol':'re10to50_v1','runs':runs},f,indent=2)
    print('Frozen selection:',a.output)

