from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,hashlib,subprocess,platform,sys
import yaml,torch
from classical.ablations import GROUPS,configurations,identity
ROOT=Path.cwd();zone=ZoneInfo('America/Sao_Paulo');started=datetime.now(zone)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):return subprocess.run(['git',*args],capture_output=True,text=True).stdout.strip()
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return None
files=[]
for p in sorted((ROOT/'configs').rglob('*')):
 if p.suffix not in ('.yaml','.yml','.json'):continue
 text=p.read_text();files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'text':text,'data':yaml.safe_load(text)})
settings=yaml.safe_load((ROOT/'configs/campaigns/pinn.yaml').read_text())['campaign'];plan=[]
for group in GROUPS:
 for variant,cfg in configurations(group,settings['seeds'],settings['steps'],settings['device'],stage=settings.get('stage')):
  seed=cfg['training']['seed'];folder=Path(settings['output_root'])/group/variant/f's{seed}_{identity(cfg)}'
  metrics=read(ROOT/folder/'metrics.json');used=read(ROOT/folder/'config_used.json')
  history=ROOT/folder/'history.csv';step=0
  if history.exists():
   with history.open() as f:
    for row in csv.DictReader(f):
     try:step=int(row['step'])
     except (ValueError,KeyError):pass
  state='concluido' if metrics and metrics.get('status')=='completed' else ('parcial' if step else ('aguarda CFD' if cfg['data']['count_per_re'] else 'planejado'))
  plan.append({'order':len(plan)+1,'group':group,'variant':variant,'seed':seed,'identity':identity(cfg),'folder':str(folder),'state':state,'last_logged_step':step,'effective_config':cfg,'config_used':used,'metrics':metrics,'config_used_sha256':sha(ROOT/folder/'config_used.json') if used else None,'final_checkpoint_sha256':sha(ROOT/folder/'final.pt') if (ROOT/folder/'final.pt').exists() else None})
versions=[]
for name in ('configs/common.yaml','configs/classical.yaml','configs/campaigns/pinn.yaml'):
 for line in git('log','-8','--format=%H%x09%aI','--',name).splitlines():
  commit,date=line.split('\t');content=git('show',f'{commit}:{name}')
  if content:versions.append({'path':name,'commit':commit,'commit_date':date,'text':content,'sha256':hashlib.sha256(content.encode()).hexdigest()})
cfd=[]
for p in sorted((ROOT/'cases').glob('re*_steady/resumo.json'),key=lambda p:float(p.parent.name[2:-7])):
 cfd.append({'case':str(p.parent.relative_to(ROOT)),'summary':read(p),'config':read(p.parent/'config_used.json'),'summary_sha256':sha(p),'check_mesh_ok':'Mesh OK.' in (p.parent/'log.checkMesh').read_text() if (p.parent/'log.checkMesh').exists() else False,'physical_review_exists':(p.parent/'physical_review.json').exists()})
studies=[]
for name in ('cases/mesh_study/mesh_study.json','results/cfd_validation/mesh_study.json','cases/stability/stability_report.json','cases/stability_consistent/stability_report.json','results/cfd_validation/stability_consistent.json'):
 p=ROOT/name
 if p.exists():studies.append({'path':name,'sha256':sha(p),'data':read(p)})
curves=[]
for run in plan:
 if run['variant']=='A0_minmax' and run['state']=='concluido':
  with (ROOT/run['folder']/'history.csv').open() as f:
   rows=list(csv.DictReader(f))
  curves.append({'seed':run['seed'],'folder':run['folder'],'steps':[int(r['step']) for r in rows],'loss':[float(r['total']) for r in rows]})
source_paths=['method/flow.py','method/nn.py','equation/navier_stokes.py','optimize/losses.py','classical/train.py','classical/ablations.py','classical/strategies.py','classical/reference.py','utils/sampling.py','cfd/campaign.py','cfd/mesh.py','cfd/studies.py','run_classical.py','run_cfd.py','run_export.py']
snapshot={'schema_version':1,'captured_start':started.isoformat(),'captured_end':datetime.now(zone).isoformat(),'root':str(ROOT),'git_head':git('rev-parse','HEAD'),'git_dirty':bool(git('status','--porcelain')),'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'mps_available_to_capture':torch.backends.mps.is_available(),'cuda_available_to_capture':torch.cuda.is_available(),'capture_note':'Device availability can be hidden by the sandbox; actual run device comes from metrics.runtime.'},'files':files,'git_config_versions':versions,'plan':plan,'cfd':cfd,'studies':studies,'references':[p.name for p in (ROOT/'data/cfd').glob('*.npz')],'baseline_curves':curves,'source_hashes':{p:sha(ROOT/p) for p in source_paths},'campaign_settings':settings}
name=f'configs_{started:%Y%m%d_%H%M%S}.json';path=ROOT/'docs/history'/name
path.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2));Path('tmp/pdfs/manual/snapshot_path.txt').write_text(str(path))
print({'snapshot':str(path),'config_files':len(files),'variants':len({r['variant'] for r in plan}),'runs_planned':len(plan),'runs_completed':sum(r['state']=='concluido' for r in plan),'references':len(snapshot['references']),'git_config_versions':len(versions)})
