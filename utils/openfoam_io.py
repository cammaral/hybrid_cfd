"""OpenFOAM ASCII snapshots: cell centres, velocities, kinematic pressure.
Exported NPZ should preserve cell volumes and a verified converged CFD summary.
"""
import hashlib,json,re
from pathlib import Path
import numpy as np

def read_field(path,components):
    s=Path(path).read_text()
    if re.search(r'format\s+binary\s*;',s):raise ValueError(f'Binary OpenFOAM field unsupported: {path}')
    m=re.search(r'internalField\s+nonuniform\s+List<[^>]+>\s+(\d+)\s*\((.*?)\)\s*;',s,re.S)
    if m is None:raise ValueError(f'Expected nonuniform ASCII field: {path}')
    v=np.fromstring(m[2].replace('(',' ').replace(')',' '),sep=' ')
    if len(v)!=int(m[1])*components:raise ValueError(f'Invalid length: {path}')
    return v.reshape(-1,components)

def export_case(case,destination,expected_re=None,*,diagnostic=False):
    case=Path(case);meta=json.loads((case/'config_used.json').read_text());report=json.loads((case/'resumo.json').read_text())
    from cfd.campaign import approved, source_hashes, numeric_times
    is_approved=approved(case)
    if not is_approved and not diagnostic:raise ValueError('Physical approval with mesh/stability evidence is missing or stale')
    if meta['mode']!='steady' or not report.get('completed') or not report.get('steady_converged'):
        raise ValueError('Only converged steady CFD is accepted')
    if diagnostic:
        imbalance=report.get('relative_mass_imbalance')
        if imbalance is None or not np.isfinite(imbalance) or imbalance>1e-4:
            raise ValueError('Diagnostic CFD requires a finite mass imbalance <= 1e-4')
        if Path(destination).resolve().parent==Path('data/cfd').resolve():
            raise ValueError('Diagnostic snapshots require a separate data directory')
    if expected_re is not None and not np.isclose(meta['reynolds'],expected_re):raise ValueError('Re mismatch')
    times=numeric_times(case)
    if not times:raise ValueError('Missing nonzero OpenFOAM output')
    latest=times[-1]
    if not re.search(r'dimensions\s*\[0 2 -2 0 0 0 0\]',(latest/'p').read_text()):
        raise ValueError('Expected kinematic OpenFOAM pressure dimensions [0 2 -2 0 0 0 0]')
    xy=read_field(latest/'C',3)[:,:2];uv=read_field(latest/'U',3)[:,:2]
    p=read_field(latest/'p',1)[:,0] # OpenFOAM incompressible kinematic pressure
    vol=read_field(latest/'V',1)[:,0]
    if not (len(xy)==len(uv)==len(p)==len(vol)) or (vol<=0).any():raise ValueError('Invalid CFD arrays')
    if not len(xy) or not all(np.isfinite(a).all() for a in (xy,uv,p,vol)):
        raise ValueError('Nonfinite/empty CFD arrays')
    r=np.hypot(xy[:,0]-meta['center_x'],xy[:,1]-meta['center_y'])
    if np.any(r<meta['diameter']/2-1e-8) or np.any(xy<0) or np.any(xy[:,0]>meta['length']) or np.any(xy[:,1]>meta['height']):
        raise ValueError('Cell centre outside fluid domain')
    x=np.column_stack((xy,np.full(len(xy),meta['reynolds'])))
    target=np.column_stack((uv,p))
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise FileExistsError(f'Refusing to overwrite {destination}')
    provenance={'approved':is_approved and not diagnostic,'diagnostic_only':diagnostic,
                'pressure':'kinematic','source_hashes':source_hashes(case),
                'physical_review_sha256':hashlib.sha256((case/'physical_review.json').read_bytes()).hexdigest() if is_approved else None,
                'geometry':{k:meta[k] for k in ('length','height','center_x','center_y','diameter','mean_velocity','density')}}
    with destination.open('xb') as f:
        np.savez_compressed(f,x=x,y=target,vol=vol,re=meta['reynolds'],provenance=json.dumps(provenance,sort_keys=True))
    destination.with_suffix('.npz.sha256').write_text(hashlib.sha256(destination.read_bytes()).hexdigest()+'\n')
    return len(x)

def load_cases(folder,Re_values,points,seed):
    rng=np.random.default_rng(seed);all_x=[];all_y=[];all_v=[]
    for re_value in Re_values:
        filename=Path(folder)/f're{re_value:g}.npz'
        if not filename.is_file():raise FileNotFoundError(filename)
        with np.load(filename) as a:
            x,y,vol=a['x'],a['y'],a['vol']
            if not np.allclose(x[:,2],re_value):raise ValueError('Re field mismatch')
            if points=='all':idx=np.arange(len(x))
            else:
                if points<0 or points>len(x):raise ValueError(f'{filename}: n_data out of range')
                idx=rng.permutation(len(x))[:points]
            all_x.append(x[idx]);all_y.append(y[idx]);all_v.append(vol[idx])
    return dict(x=np.concatenate(all_x),y=np.concatenate(all_y),vol=np.concatenate(all_v))

def evaluate(model,folder,Re_values,device):
    import torch
    results={}
    dtype=next(model.parameters()).dtype
    for Re in Re_values:
        with np.load(Path(folder)/f're{Re:g}.npz') as a:x,y,v=a['x'],a['y'],a['vol']
        chunks=[]
        with torch.no_grad():
            for xx in np.array_split(x,max(1,int(np.ceil(len(x)/1024)))):
                chunks.append(model(torch.as_tensor(xx,dtype=dtype,device=device)).cpu().numpy())
        pred=np.concatenate(chunks);norm=np.sum(v[:,None]*y*y,axis=0)
        rel=np.sqrt(np.sum(v[:,None]*(pred-y)**2,axis=0)/np.maximum(norm,1.e-20))
        results[f'{Re:g}']=dict(relative_l2=dict(zip(('u','v','p'),map(float,rel))),n=len(x))
    return results
