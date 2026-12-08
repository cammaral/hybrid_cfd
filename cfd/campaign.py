"""Safe staged OpenFOAM cases and audit data; numerical success is not approval."""
from datetime import datetime, timezone
import hashlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from cfd import openfoam_legacy as foam

INPUTS=('0/U','0/p','constant/transportProperties','constant/turbulenceProperties',
        'system/controlDict','system/fvSchemes','system/fvSolution','mesh/cylinder.geo')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(config):
    # Code changes to the mesh/writer invalidate reuse too.
    payload={'config':config,'mesh_source':digest(Path(__file__).with_name('mesh.py')),
             'writer_source':digest(Path(foam.__file__))}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def save(path, data):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def hashes(case, paths):
    return {str(p):digest(case/p) for p in paths if (case/p).is_file()}


def tool_command(name, *arguments):
    if shutil.which(name): return [name,*map(str,arguments)]
    if name!='gmsh' and shutil.which('openfoam'):
        return ['openfoam',name,*map(str,arguments)]
    raise FileNotFoundError(f'{name} unavailable; activate OpenFOAM or its openfoam wrapper')


def execute(case, name, arguments, logname):
    log=case/logname
    if log.exists():
        archive=case/'log_archive';archive.mkdir(exist_ok=True)
        shutil.copy2(log,archive/(logname+'.'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
    command=tool_command(name,*arguments)
    environment=os.environ.copy()
    if name=='gmsh':
        # Homebrew Gmsh must not load OpenFOAM's bundled libiconv/libc++.
        for key in list(environment):
            if key.startswith('DYLD_'): environment.pop(key)
    with log.open('w') as f:
        result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=environment)
    if result.returncode:
        tail='\n'.join(log.read_text(errors='replace').splitlines()[-15:])
        raise RuntimeError(f'{name} exit={result.returncode}; {log}\n{tail}')


def numeric_times(case):
    return sorted((p for p in Path(case).iterdir() if p.is_dir() and
                   re.fullmatch(r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',p.name) and
                   float(p.name)>0 and (p/'U').is_file() and (p/'p').is_file()),key=lambda p:float(p.name))


def inspect_case(case):
    case=Path(case)
    if not case.exists(): return {'state':'not_created','case':str(case)}
    state=json.loads((case/'campaign.json').read_text()) if (case/'campaign.json').exists() else {}
    summary=json.loads((case/'resumo.json').read_text()) if (case/'resumo.json').exists() else {}
    if summary.get('completed') and summary.get('steady_converged'):
        status='numerically_converged_unvalidated'
        if approved(case): status='physically_approved'
    elif state.get('error'): status='failed'
    elif numeric_times(case) or (case/'log.solver').exists(): status='partially_executed'
    elif (case/'config_used.json').exists(): status='prepared'
    else: status='unmanaged_existing'
    return {'state':status,'case':str(case),'error':state.get('error'),**summary}


def source_hashes(case):
    case=Path(case); times=numeric_times(case)
    paths=[*map(Path,INPUTS),Path('config_used.json'),Path('resumo.json'),Path('log.solver'),Path('log.checkMesh')]
    paths += [p.relative_to(case) for p in (case/'constant/polyMesh').glob('*') if p.is_file()]
    if times: paths += [times[-1].relative_to(case)/f for f in ('U','p','C','V')]
    return hashes(case, paths)


def approved(case):
    case=Path(case); path=case/'physical_review.json'
    if not path.is_file(): return False
    review=json.loads(path.read_text())
    return (review.get('approved') is True and review.get('source_hashes')==source_hashes(case)
            and review.get('mesh_independence',{}).get('passed') is True
            and review.get('steady_stability',{}).get('passed') is True)


def run_case(case, config, prepare_only=False):
    case=Path(case).resolve();case.parent.mkdir(parents=True,exist_ok=True)
    with (case.parent/f'.{case.name}.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError(f'{case}: another CFD process holds the lock')
        return _run_case(case,config,prepare_only)


def _run_case(case, config, prepare_only=False):
    case=Path(case).resolve();foam.validate(config)
    expected=fingerprint(config)
    if not case.exists():
        case.mkdir(parents=True)
        foam.write_case(case,config)
        state={'fingerprint':expected,'inputs':hashes(case,map(Path,INPUTS)),
               'completed_stages':[],'physically_validated':False}
        save(case/'campaign.json',state)
    else:
        if not (case/'campaign.json').exists():
            raise ValueError(f'{case}: unmanaged existing case; no automatic reuse')
        state=json.loads((case/'campaign.json').read_text())
        if state['fingerprint']!=expected or state['inputs']!=hashes(case,map(Path,INPUTS)):
            raise ValueError(f'{case}: configuration/code/input fingerprint changed; use a new case root')
        meshfiles=[Path(p) for p in state.get('mesh_hashes',{})]
        if state.get('mesh_hashes') and state['mesh_hashes']!=hashes(case,meshfiles):
            raise ValueError(f'{case}: mesh changed; use a new case root')
    if prepare_only: return inspect_case(case)
    if inspect_case(case)['state'] in ('physically_approved','numerically_converged_unvalidated'):
        return inspect_case(case)
    state.pop('error',None)
    def stage(name,operation):
        if name in state['completed_stages']: return
        operation();state['completed_stages'].append(name);save(case/'campaign.json',state)
    try:
        stage('gmsh',lambda:execute(case,'gmsh',['-3',case/'mesh/cylinder.geo','-format','msh2','-o',case/'mesh/cylinder.msh'],'log.gmsh'))
        def convert():
            execute(case,'gmshToFoam',['-case',case,case/'mesh/cylinder.msh'],'log.gmshToFoam')
            boundary=case/'constant/polyMesh/boundary';text=boundary.read_text()
            for patch in ('frontAndBack','walls','cylinder'):
                kind='empty' if patch=='frontAndBack' else 'wall'
                text,n=re.subn(r'(\b'+patch+r'\s*\{[^{}]*?\btype\s+)\w+(;)',rf'\g<1>{kind}\2',text)
                if n!=1: raise ValueError(f'Missing/duplicate mesh patch {patch}')
            for patch in ('inlet','outlet'):
                if not re.search(r'\b'+patch+r'\s*\{',text): raise ValueError(f'Missing patch {patch}')
            boundary.write_text(text)
            state['mesh_hashes']=hashes(case,[p.relative_to(case) for p in boundary.parent.iterdir() if p.is_file()])
        stage('convert',convert)
        def check():
            execute(case,'checkMesh',['-case',case,'-allGeometry','-allTopology'],'log.checkMesh')
            if 'Mesh OK.' not in (case/'log.checkMesh').read_text(): raise RuntimeError('checkMesh did not approve mesh')
        stage('checkMesh',check)
        control=case/'system/controlDict'
        times=numeric_times(case)
        limit=config['max_iterations'] if config['mode']=='steady' else config['end_time']
        if times and float(times[-1].name)>=limit:
            raise RuntimeError('Configured solver budget exhausted without accepted convergence; '
                               'preserve this case and use a new case root/configuration to extend it')
        if numeric_times(case):
            control.write_text(re.sub(r'startFrom\s+\w+;', 'startFrom latestTime;',control.read_text()))
            state['inputs']=hashes(case,map(Path,INPUTS));save(case/'campaign.json',state)
        solver='simpleFoam' if config['mode']=='steady' else 'pimpleFoam'
        execute(case,solver,['-case',case],'log.solver')
        foam.report(case,config)
        state['completed_stages'].append('solver')
        save(case/'campaign.json',state)
    except Exception as error:
        state['error']=str(error);save(case/'campaign.json',state)
        raise
    return inspect_case(case)


def mesh_diagnostics(case):
    log=Path(case)/'log.checkMesh'
    if not log.exists(): return {'available':False}
    text=log.read_text(errors='replace')
    cells=re.search(r'cells:\s*(\d+)',text)
    nonorth=re.search(r'non-orthogonality Max:\s*([\d.eE+-]+)',text)
    skew=re.search(r'Max skewness =\s*([\d.eE+-]+)',text)
    return {'available':True,'checkMesh_ok':'Mesh OK.' in text,
            'cells':int(cells[1]) if cells else None,
            'max_nonorthogonality':float(nonorth[1]) if nonorth else None,
            'max_skewness':float(skew[1]) if skew else None}
