#!/usr/bin/env python3
"""Optional OpenFOAM steady-case generation. Existing cases are never modified."""
import argparse,json,sys,subprocess
from pathlib import Path
from utils.config import load

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--common',default='configs/common.yaml')
    p.add_argument('--config',default='configs/experiment.yaml')
    p.add_argument('--re',type=float,nargs='*')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();cfg=load(a.common,a.config)
    res=a.re or cfg['problem']['reynolds']['cfd_train']
    for re in res:
        lo,hi=cfg['problem']['reynolds']['range']
        if not lo<=re<=hi:raise ValueError(f'Re={re} outside configured domain')
        out=ROOT/'cases'/f're{re:g}_steady'
        if out.exists():
            print('SKIP existing:',out);continue
        parameters=json.loads((ROOT/'configs/openfoam_template.json').read_text())
        parameters.update(cfg['problem']['geometry']);parameters['reynolds']=float(re)
        parameters['mode']='steady'
        temp=ROOT/'configs'/f'.re{re:g}.json'
        try:
            temp.write_text(json.dumps(parameters,indent=2))
            cmd=[sys.executable,'-m','cfd.openfoam_legacy','--config',str(temp),'--case',str(out)]
            if a.prepare_only:cmd+=['--prepare-only']
            subprocess.run(cmd,cwd=ROOT,check=True)
        finally:
            temp.unlink(missing_ok=True)

if __name__=='__main__':main()
