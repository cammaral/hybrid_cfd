#!/usr/bin/env python3
"""Export converged OpenFOAM steady cell-centre data to data/cfd/re*.npz."""
import argparse
from pathlib import Path
from utils.config import load
from utils.openfoam_io import export_case


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--common',default='configs/common.yaml')
    p.add_argument('--config',default='configs/experiment.yaml')
    p.add_argument('--re',nargs='*',type=float)
    a=p.parse_args();cfg=load(a.common,a.config)
    re_cfg=cfg['problem']['reynolds']
    res=a.re or sorted(set(re_cfg['cfd_train']+re_cfg['validation']+re_cfg['test']))
    for re in res:
        folder=Path('cases')/f're{re:g}_steady'
        out=Path(cfg['data']['directory'])/f're{re:g}.npz'
        if out.exists():
            print('SKIP existing:',out);continue
        print(folder,'->',out,export_case(folder,out,re),'cells')

if __name__=='__main__':main()
