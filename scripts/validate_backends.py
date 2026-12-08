#!/usr/bin/env python3
"""Run small backend diagnostics and persisted training checks, never overwrite.

Run from the repository root. This verifies software infrastructure, not CFD
accuracy. Missing hardware is recorded as untested; subprocess failures fail.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
        raise RuntimeError('Unset PYTORCH_ENABLE_MPS_FALLBACK to validate without CPU fallback')
    report={'python':sys.version,'torch':torch.__version__,
            'hardware':{'cpu':True,'mps':torch.backends.mps.is_available(),
                        'cuda':torch.cuda.is_available()},'commands':[]}
    try:
        commands=[('pytest',['-m','pytest','-q'])]
        for device,available in report['hardware'].items():
            if not available:
                continue
            for method in ('MLP','HSWAP'):
                commands.append((f'check_{method}_{device}',[
                    'run_backend_check.py','--method',method,'--device',device]))
            commands.append((f'classical_{device}',[
                'run_classical.py','--mode','fixed','--re','20','--smoke',
                '--width','8','--blocks','2','--device',device,
                '--output',str(out/f'classical_{device}')]))
            for mode in ('trainable','frozen'):
                commands.append((f'hybrid_{device}_{mode}',[
                    'run.py','--smoke','--method','HSWAP','--pattern','original',
                    '--qubits','3','--layers','2','--width','6','--blocks','2',
                    '--mode',mode,'--device',device,
                    '--output',str(out/f'hybrid_{device}_{mode}')]))
        for label,arguments in commands:
            cmd=[sys.executable,*arguments]
            log=out/f'{label}.log'
            print('RUN',label,flush=True)
            with log.open('w') as f:
                result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            report['commands'].append({'label':label,'argv':cmd,
                                       'returncode':result.returncode,'log':str(log)})
            print(log.read_text(),flush=True)
            if result.returncode:
                raise RuntimeError(f'{label} failed; see {log}')
        # Check the on-disk artifacts, including actual quantum weight updates.
        for device,available in report['hardware'].items():
            if not available:
                continue
            for mode in ('classical','trainable','frozen'):
                folder=out/(f'classical_{device}' if mode=='classical' else f'hybrid_{device}_{mode}')
                initial=torch.load(folder/'initial.pt',map_location='cpu',weights_only=True)
                final=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
                assert any(not torch.equal(initial[k],final[k]) for k in initial)
                metrics=json.loads((folder/'metrics.json').read_text())
                assert metrics['status']=='completed'
                assert (folder/'checkpoint.pt').is_file()
                if mode!='classical':
                    key='model.qnn.q_layer.weights'
                    assert torch.equal(initial[key],final[key])==(mode=='frozen')
                    assert metrics['scrambling_initial'] and metrics['scrambling_final']
                    assert (folder/'scrambling_history.csv').is_file()
        report['status']='passed'
    finally:
        (out/'validation_summary.json').write_text(json.dumps(report,indent=2))
    print('Validated artifacts:',out,flush=True)


if __name__=='__main__':
    main()
