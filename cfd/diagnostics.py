"""Physical observables for mesh and stability studies (kinematic pressure)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from cfd.campaign import execute, numeric_times, source_hashes, approved, digest, inspect_case, mesh_diagnostics, save
from utils.openfoam_io import read_field
from utils.config import load


def ensure_fields(case):
    case=Path(case);times=numeric_times(case)
    if not times:raise ValueError(f'No nonzero U/p fields: {case}')
    latest=times[-1]
    for field,func in [('C','writeCellCentres'),('V','writeCellVolumes')]:
        if not (latest/field).is_file():
            execute(case,'postProcess',['-case',case,'-func',func,'-latestTime'],f'log.{func}')
        if not (latest/field).is_file():raise ValueError(f'Missing {latest/field} after postProcess')
    return latest


def coefficients(case):
    rows=[]
    paths=sorted((Path(case)/'postProcessing/coefficients').glob('*/coefficient.dat'),
                 key=lambda p:float(p.parent.name))
    for p in paths:
        a=np.loadtxt(p,comments='#',ndmin=2)
        if len(a):rows.extend(a)
    if not rows:raise ValueError('Missing force coefficients')
    a=np.asarray(rows)
    if not np.isfinite(a).all():raise ValueError('Nonfinite force coefficients')
    _,idx=np.unique(a[:,0][::-1],return_index=True)
    a=a[len(a)-1-idx];return a[np.argsort(a[:,0])]


def observables(case):
    case=Path(case);meta=json.loads((case/'config_used.json').read_text())
    last=ensure_fields(case)
    xy=read_field(last/'C',3)[:,:2];uv=read_field(last/'U',3)[:,:2];p=read_field(last/'p',1)[:,0]
    coeff=coefficients(case);tail=coeff[-max(10,len(coeff)//10):]
    # Interpolate at fixed physical probes; nearest-cell noise is avoided.
    from scipy.interpolate import LinearNDInterpolator
    cx,cy,D,U=(meta[k] for k in ('center_x','center_y','diameter','mean_velocity'))
    f=LinearNDInterpolator(xy,np.column_stack((uv,p)))
    probes=np.column_stack((cx+D*np.array([1,2,4,6,8]),np.full(5,cy)))
    wake=f(probes)
    if not np.isfinite(wake).all():raise ValueError('Wake probes outside fluid triangulation')
    # Probes a finite distance from cylinder faces, avoiding interpolation in solid.
    pp=f(np.array([[cx-.6*D,cy],[cx+.6*D,cy]]))[:,2]
    summary=json.loads((case/'resumo.json').read_text())
    return {'cd':float(coeff[-1,1]),'cl':float(coeff[-1,4]),
            'cd_tail_std':float(tail[:,1].std()),'cl_tail_std':float(tail[:,4].std()),
            'pressure_drop_probes':float(pp[0]-pp[1]),
            'pressure_probe_offset_diameters':.6,
            'wake_x_diameters':[1,2,4,6,8],'wake_u_over_U':(wake[:,0]/U).tolist(),
            'wake_v_over_U':(wake[:,1]/U).tolist(),
            'mass_imbalance':summary.get('relative_mass_imbalance'),
            'source_hashes':source_hashes(case)}


def audit_main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-root',type=Path,default=Path('cases'))
    p.add_argument('--output',type=Path,default=Path('results/cfd_validation'))
    p.add_argument('--re',type=float,nargs='+')
    p.add_argument('--approve',action='store_true')
    p.add_argument('--mesh-report',type=Path,default=Path('cases/mesh_study/mesh_study.json'))
    p.add_argument('--stability-report',type=Path,default=Path('cases/stability/stability_report.json'))
    a=p.parse_args(argv);cfg=load();rs=cfg['problem']['reynolds']
    res=a.re or sorted(set(rs['cfd_train']+rs['validation']+rs['test']))
    rows=[];details=[];failed=False
    for re in res:
        case=a.case_root/f're{re:g}_steady';state=inspect_case(case);mesh=mesh_diagnostics(case)
        row={'reynolds':re,'state':state['state'],'completed':state.get('completed',False),
             'simple_converged':state.get('steady_converged',False),**mesh,
             'mass_imbalance':state.get('relative_mass_imbalance'),'approved':approved(case)}
        row['last_iteration']=state.get('last_time_or_iteration')
        row['max_outer_residual']=max((v for v in state.get('last_outer_initial_residuals',{}).values() if v is not None),default=None)
        if state.get('volume_flux'):
            meta=json.loads((case/'config_used.json').read_text())
            target=meta['mean_velocity']*meta['height']*meta['thickness']
            row['inlet_flux_target_relative_error']=abs(abs(state['volume_flux']['inlet'])-target)/target
        detail={'reynolds':re,'case':str(case),'state':state,'mesh':mesh}
        try:
            if not state.get('completed'):raise ValueError('Numerical completion is incomplete')
            obs=observables(case);detail['observables']=obs
            row.update(cd=obs['cd'],cl=obs['cl'],pressure_drop=obs['pressure_drop_probes'],
                       cd_tail_std=obs['cd_tail_std'],cl_tail_std=obs['cl_tail_std'])
            if not state.get('steady_converged'):
                raise ValueError('SIMPLE tolerance not reached; observables are diagnostic only')
            if a.approve:
                if not mesh.get('checkMesh_ok') or obs['mass_imbalance'] is None or obs['mass_imbalance']>1e-4:
                    raise ValueError('Mesh or mass conservation rejected')
                studies=json.loads(a.mesh_report.read_text())['studies']
                study=next((s for s in studies if s['reynolds']==re and s.get('passed')),None)
                if study is None:raise ValueError('Matched passing mesh study required (no automatic extrapolation)')
                entry=next((e for e in study['entries'] if e['scale']==1.),None)
                if entry is None or entry['observables']['source_hashes']!=source_hashes(case):
                    raise ValueError('Mesh evidence source hashes do not match case')
                result=next((r for r in json.loads(a.stability_report.read_text())['results']
                             if r['reynolds']==re and r.get('passed')),None)
                if result is None or result['source_hashes']!=source_hashes(case):
                    raise ValueError('Matched transient stability/decay evidence required')
                review={'approved':True,'source_hashes':source_hashes(case),
                        'mesh_independence':study,'steady_stability':result,
                        'mesh_report_sha256':digest(a.mesh_report),'stability_report_sha256':digest(a.stability_report),
                        'scope':'Operational approval under recorded mesh and finite-horizon stability tolerances, not mathematical proof'}
                if (case/'physical_review.json').exists() and not approved(case):
                    raise ValueError('Stale review exists; preserve it and use a separately reviewed case')
                save(case/'physical_review.json',review);row['approved']=approved(case)
            row['pending_reason']='' if row['approved'] else 'Physical mesh/stability review pending'
        except Exception as e:row['pending_reason']=str(e);detail['error']=str(e);failed=failed or a.approve
        rows.append(row);details.append(detail);print(json.dumps(row),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    save(a.output/'cases.json',{'cases':details,'rows':rows})
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (a.output/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    if failed:raise SystemExit(1)

