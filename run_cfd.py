#!/usr/bin/env python3
"""Staged resumable CFD campaign; failures are recorded and other Re continue."""
import argparse
from copy import deepcopy
import json
import yaml
from pathlib import Path
from cfd.campaign import inspect_case, mesh_diagnostics, run_case, save
from utils.config import load


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--common',default='configs/common.yaml')
    p.add_argument('--config',default='configs/experiment.yaml')
    p.add_argument('--template',default='configs/openfoam_template.json')
    p.add_argument('--case-root',type=Path,default=Path('cases'))
    p.add_argument('--re',type=float,nargs='*')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--mode',choices=['steady','transient'],default='steady')
    p.add_argument('--mesh-scale',type=float,default=1.)
    p.add_argument('--action',choices=['run','audit','mesh_study','stability','export','verify_references'])
    a=p.parse_args(argv)
    campaign=(yaml.safe_load(Path(a.config).read_text()) or {}).get('campaign')
    if campaign or a.action:
        settings=dict(campaign or {});action=a.action or settings.pop('action','run')
        settings.pop('action',None)
        if a.re is not None:settings['re']=a.re
        if action=='run':
            for key,value in settings.items():
                if not hasattr(a,key):raise ValueError(f'Unknown CFD campaign setting: {key}')
                setattr(a,key,Path(value) if key in ('case_root',) else value)
        else:
            arguments=[]
            for key,value in settings.items():
                flag='--'+key.replace('_','-')
                if isinstance(value,bool):
                    if value:arguments.append(flag)
                else:arguments.extend([flag,*map(str,value if isinstance(value,list) else [value])])
            if action=='audit':
                from cfd.diagnostics import audit_main
                return audit_main(arguments)
            if action in ('mesh_study','stability'):
                from cfd.studies import mesh_main,stability_main
                return (mesh_main if action=='mesh_study' else stability_main)(arguments)
            if action in ('export','verify_references'):
                from run_export import main as export
                if action=='verify_references':arguments.append('--check-only')
                return export(arguments)
    cfg=load(a.common) if campaign else load(a.common,a.config)
    rcfg=cfg['problem']['reynolds']
    res=a.re or sorted(set(rcfg['cfd_train']+rcfg['validation']+rcfg['test']))
    rows=[];failures=[]
    for re in res:
        re=float(re)
        case=a.case_root/f're{re:g}_{a.mode}'
        try:
            lo,hi=rcfg['range']
            if not lo<=re<=hi:raise ValueError(f'Re={re} outside configured domain')
            if a.mesh_scale<=0:raise ValueError('mesh-scale must be positive')
            parameters=json.loads(Path(a.template).read_text())
            parameters.update(cfg['problem']['geometry']);parameters.update(reynolds=re,mode=a.mode)
            for key in ('mesh_far','mesh_cylinder','mesh_wake'):
                if key in parameters:parameters[key]*=a.mesh_scale
            result=inspect_case(case) if a.status else run_case(case,parameters,a.prepare_only)
            rows.append({'reynolds':re,**result,'mesh':mesh_diagnostics(case)})
            if result['state']=='failed':failures.append(re)
        except Exception as e:
            failures.append(re);rows.append({'reynolds':re,'case':str(case),'state':'failed','error':str(e)})
        print(json.dumps(rows[-1]),flush=True)
    a.case_root.mkdir(parents=True,exist_ok=True)
    save(a.case_root/'campaign_report.json',{'cases':rows,'failed_reynolds':failures})
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
