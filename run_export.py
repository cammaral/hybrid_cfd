#!/usr/bin/env python3
"""Export only physically approved steady references; audit failures per Re."""
import argparse
import json
from pathlib import Path
from cfd.campaign import approved, save
from cfd.diagnostics import ensure_fields
from utils.config import load
from utils.openfoam_io import export_case
from utils.reference import load_snapshot, verify_provenance


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--common',default='configs/common.yaml')
    p.add_argument('--config',default='configs/experiment.yaml')
    p.add_argument('--case-root',type=Path,default=Path('cases'))
    p.add_argument('--re',nargs='*',type=float)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--diagnostic',action='store_true',help='Exploratory converged CFD only; separate data directory, no physical approval')
    a=p.parse_args(argv);cfg=load(a.common,a.config);rs=cfg['problem']['reynolds']
    res=a.re or sorted(set(rs['cfd_train']+rs['validation']+rs['test']))
    rows=[];failed=False
    for re in res:
        case=a.case_root/f're{re:g}_steady';out=Path(cfg['data']['directory'])/f're{re:g}.npz'
        try:
            if out.exists():
                verify_provenance(out,cfg['problem']['geometry']);load_snapshot(out.parent,re)
                result='verified_existing'
            elif a.check_only:raise FileNotFoundError(f'{out}: missing reference')
            else:
                if not a.diagnostic and not approved(case):raise ValueError('Missing/stale physical approval: mesh independence and steady stability required')
                ensure_fields(case);export_case(case,out,re,diagnostic=a.diagnostic);result='exported_diagnostic' if a.diagnostic else 'exported'
            rows.append({'reynolds':re,'status':result,'file':str(out)})
        except Exception as e:
            failed=True;rows.append({'reynolds':re,'status':'refused','error':str(e)})
        print(json.dumps(rows[-1]),flush=True)
    report=a.case_root/'export_report.json';a.case_root.mkdir(parents=True,exist_ok=True)
    save(report,{'references':rows})
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
