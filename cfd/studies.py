#!/usr/bin/env python3
"""Small three-mesh study at representative Re; never equate it with stability."""
import argparse
from copy import deepcopy
import json
import shutil
from pathlib import Path
import numpy as np
from cfd.campaign import run_case, save, mesh_diagnostics, execute, numeric_times, source_hashes
from cfd.diagnostics import observables, coefficients, ensure_fields
from utils.config import load
from cfd.openfoam_legacy import write_case, report
from utils.openfoam_io import read_field


def mesh_main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--re',nargs='+',type=float,default=[10,30,50])
    p.add_argument('--scales',nargs='+',type=float,default=[1.25,1.,.8])
    p.add_argument('--root',type=Path,default=Path('cases/mesh_study'))
    p.add_argument('--output',type=Path)
    a=p.parse_args(argv);cfg=load();template=json.loads(Path('configs/openfoam_template.json').read_text())
    report_path=a.output or a.root/'mesh_study.json'
    rows=json.loads(report_path.read_text()).get('studies',[]) if report_path.exists() else []
    failed=False
    for re in a.re:
        entries=[]
        for scale in sorted(a.scales,reverse=True):
            c=deepcopy(template);c.update(cfg['problem']['geometry']);c.update(reynolds=re,mode='steady')
            for k in ('mesh_far','mesh_cylinder','mesh_wake'):c[k]*=scale
            folder=Path('cases')/f're{re:g}_steady' if scale==1 else a.root/f'scale{scale:g}'/f're{re:g}_steady'
            try:
                run_case(folder,c);o=observables(folder)
                entries.append({'scale':scale,'case':str(folder),'mesh':mesh_diagnostics(folder),'observables':o})
            except Exception as e:entries.append({'scale':scale,'case':str(folder),'error':str(e)});failed=True
        comparison={'reynolds':re,'entries':entries,'passed':False}
        if len(entries)>=3 and all('observables' in e for e in entries):
            base=next(e for e in entries if e['scale']==1.)['observables'];fine=entries[-1]['observables']
            diff={'cd_relative':abs(base['cd']-fine['cd'])/abs(fine['cd']),
                  'cl_absolute':abs(base['cl']-fine['cl']),
                  'pressure_drop_relative':abs(base['pressure_drop_probes']-fine['pressure_drop_probes'])/max(abs(fine['pressure_drop_probes']),1e-12),
                  'wake_u_rms_over_U':float(np.sqrt(np.mean((np.array(base['wake_u_over_U'])-fine['wake_u_over_U'])**2)))}
            comparison['base_vs_fine']=diff
            comparison['thresholds']={'cd_relative':.02,'cl_absolute':.005,'pressure_drop_relative':.02,'wake_u_rms_over_U':.02}
            comparison['passed']=all(v<=comparison['thresholds'][k] for k,v in diff.items())
            comparison['note']='Two finest grid agreement screening, not asymptotic GCI proof; review coarse/base trend too.'
        rows=[r for r in rows if r['reynolds']!=re]+[comparison];rows.sort(key=lambda r:r['reynolds'])
        a.root.mkdir(parents=True,exist_ok=True)
        report_path.parent.mkdir(parents=True,exist_ok=True)
        save(report_path,{'studies':rows,'physically_validated':False})
        print(json.dumps(comparison),flush=True)
    if failed:raise SystemExit(1)



def paired_stability(root,report_path):
    """Subtract the unperturbed transient control, avoiding solver-switch drift."""
    records=[]
    for path in Path(root).glob('*/stability_result.json'):
        result=json.loads(path.read_text());case=path.parent
        settings=json.loads((case/'stability_input.json').read_text())
        amplitude=settings['amplitude']
        control=case.with_name(case.name.replace(f'_a{amplitude:g}_','_a0_'))
        if amplitude>0 and (control/'stability_result.json').exists():
            other=json.loads((control/'stability_input.json').read_text())
            if {k:v for k,v in settings.items() if k!='amplitude'}!={k:v for k,v in other.items() if k!='amplitude'}:
                raise ValueError('Paired transient control configuration mismatch')
            source=Path('cases')/f're{result["reynolds"]:g}_steady'
            volume=read_field(numeric_times(source)[-1]/'V',1)[:,0]
            def distance(a,b):
                delta=read_field(a/'U',3)-read_field(b/'U',3)
                return float(np.sqrt(np.average(np.sum(delta[:,:2]**2,axis=1),weights=volume))/.2)
            initial=distance(case/'0',control/'0')
            final=distance(numeric_times(case)[-1],numeric_times(control)[-1])
            result.update(paired_initial_rms_over_U=initial,paired_final_rms_over_U=final,
                          control_case=str(control),control_source_hashes=source_hashes(control))
            quiet=result['tail_cl_std']<1e-4 and result['tail_cd_std']<1e-4
            result['passed']=bool(result['source_steady_converged'] and result['duration_Ut_over_D']>=80 and final<initial*.25 and quiet)
            result['status']='finite_horizon_paired_decay' if result['passed'] else 'inconclusive_or_unsteady'
            save(path,result)
        records.append(result)
    save(report_path,{'results':records})


def stability_main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--re',nargs='+',type=float,default=[45,48,50])
    p.add_argument('--end-time',type=float,default=40.)
    p.add_argument('--root',type=Path,default=Path('cases/stability'))
    p.add_argument('--amplitude',type=float,default=.001)
    p.add_argument('--output',type=Path)
    a=p.parse_args(argv);report_path=a.output or a.root/'stability_report.json'
    results=json.loads(report_path.read_text()).get('results',[]) if report_path.exists() else []
    results=[r for r in results if r['reynolds'] not in a.re];failed=False
    for re in a.re:
        source=Path('cases')/f're{re:g}_steady'
        case=a.root/f're{re:g}_perturbed_t{a.end_time:g}_a{a.amplitude:g}_consistent'
        try:
            summary=json.loads((source/'resumo.json').read_text())
            if not numeric_times(source):raise ValueError('No complete source U/p snapshot')
            latest=ensure_fields(source)
            signature=source_hashes(source)
            c=json.loads((source/'config_used.json').read_text())
            c.update(mode='transient',end_time=a.end_time,write_interval=max(.5,a.end_time/40))
            # A stability diagnostic must preserve the steady spatial scheme.
            c['velocity_gradient']=c['effective_velocity_gradient']
            diagnostic_input={'source_hashes':signature,'end_time':a.end_time,
                              'amplitude':a.amplitude,'velocity_gradient':c['velocity_gradient'],'method_version':2}
            if case.exists():
                state=json.loads((case/'stability_input.json').read_text())
                if state!=diagnostic_input:
                    raise ValueError('Stability input changed; choose a new root')
                if (case/'stability_result.json').exists():
                    results.append(json.loads((case/'stability_result.json').read_text()));continue
                # Preserve failed partial transients: do not blindly restart.
                raise ValueError('Partial diagnostic exists; inspect it or use a new root')
            case.mkdir(parents=True);write_case(case,c)
            shutil.copytree(source/'constant/polyMesh',case/'constant/polyMesh')
            save(case/'stability_input.json',diagnostic_input)
            xy=read_field(latest/'C',3)[:,:2];velocity=read_field(latest/'U',3)
            x,y=xy.T;D,U=c['diameter'],c['mean_velocity']
            left,right=c['center_x']+D,c['center_x']+8*D
            lower,upper=max(0,c['center_y']-D),min(c['height'],c['center_y']+D)
            mask=(x>left)&(x<right)&(y>lower)&(y<upper)
            sx=np.pi*(x[mask]-left)/(right-left);sy=np.pi*(y[mask]-lower)/(upper-lower)
            perturbed=velocity.copy();amp=a.amplitude*U*D
            perturbed[mask,0]+=amp*np.sin(sx)**2*np.sin(2*sy)*np.pi/(upper-lower)
            perturbed[mask,1]-=amp*np.sin(2*sx)*np.pi/(right-left)*np.sin(sy)**2
            text=(latest/'U').read_text();import re as regex
            body='\n'.join('('+ ' '.join(f'{v:.12g}' for v in row)+')' for row in perturbed)
            text,n=regex.subn(r'(internalField\s+nonuniform\s+List<vector>\s+\d+\s*\()(.*?)(\)\s*;)',lambda m:m[1]+'\n'+body+'\n'+m[3],text,count=1,flags=regex.S)
            if n!=1:raise ValueError('Could not perturb source velocity field')
            (case/'0/U').write_text(text);shutil.copy2(latest/'p',case/'0/p')
            execute(case,'pimpleFoam',['-case',case],'log.solver');report(case,c)
            cf=coefficients(case);tail=cf[cf[:,0]>=a.end_time*.75]
            final=numeric_times(case)[-1]
            vfinal=read_field(final/'U',3);vol=read_field(latest/'V',1)[:,0]
            distance=float(np.sqrt(np.average(np.sum((vfinal[:,:2]-velocity[:,:2])**2,axis=1),weights=vol))/U)
            initial=float(np.sqrt(np.average(np.sum((perturbed[:,:2]-velocity[:,:2])**2,axis=1),weights=vol))/U)
            duration=a.end_time*U/D
            quiet=float(tail[:,4].std())<1e-4 and float(tail[:,1].std())<1e-4
            # A stricter decay criterion avoids declaring stability from quiet forces alone.
            passed=summary.get('steady_converged',False) and duration>=80 and distance<initial*.25 and quiet
            result={'reynolds':re,'case':str(case),'passed':bool(passed),
                    'status':'finite_horizon_decay' if passed else 'inconclusive_or_unsteady',
                    'source_hashes':signature,'duration_Ut_over_D':duration,
                    'source_steady_converged':summary.get('steady_converged',False),
                    'initial_velocity_rms_over_U':initial,'final_velocity_rms_over_U':distance,
                    'tail_cl_std':float(tail[:,4].std()),'tail_cd_std':float(tail[:,1].std()),
                    'note':'Finite horizon decay is not an eigenvalue stability proof; near-critical cases need longer horizons and timestep refinement'}
            save(case/'stability_result.json',result);results.append(result)
        except Exception as e:failed=True;results.append({'reynolds':re,'passed':False,'error':str(e)})
        report_path.parent.mkdir(parents=True,exist_ok=True);save(report_path,{'results':results})
        print(json.dumps(results[-1]),flush=True)
    report_path.parent.mkdir(parents=True,exist_ok=True);save(report_path,{'results':results})
    paired_stability(a.root,report_path)
    if failed:raise SystemExit(1)

