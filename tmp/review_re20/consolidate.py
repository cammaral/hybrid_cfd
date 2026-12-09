import csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from method.flow import FlowNet
from classical.reference import split_indices,evaluate_reference
from evaluation.physics import evaluate_pde_residuals,evaluate_force_coefficients
from utils.sampling import sample_bundle
from cfd.diagnostics import coefficients
from copy import deepcopy

torch.set_num_threads(1)
out=Path('results/classical/cfd_re20_comparison')
dataset=Path('data/cfd_diagnostic_re20/re20.npz')
with np.load(dataset,allow_pickle=False) as z:
    # Retain only validation labels; test labels are not evaluated or plotted.
    idx=split_indices(len(z['x']),2026)['validation']
    x=z['x'][idx];truth=z['y'][idx];vol=z['vol'][idx]
    provenance=json.loads(str(z['provenance']))
w=vol/vol.sum();scales=np.array([.2,.2,.04]);cf=coefficients('cases/re20_steady')[-1]
report={'scope':'Re20, seed42, diagnostic CFD; spatial validation only',
        'n_validation':len(x),'reference_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),
        'reference_approved':provenance['approved'],'cfd_forces':{'cd':float(cf[1]),'cl':float(cf[4])},'runs':{}}
predictions={};models={};histories={};validation_histories={}
def fluxes(net,c,n=2048):
    g=c['problem']['geometry'];L,H,D,U=[g[k] for k in ('length','height','diameter','mean_velocity')]
    q=(np.arange(n)+.5)/n
    def uv(xy):
        with torch.no_grad():return net(torch.tensor(np.column_stack((xy,np.full(len(xy),20))),dtype=torch.float32)).numpy()[:,:2]
    qi=H*uv(np.column_stack((0*q,H*q)))[:,0].mean();qo=H*uv(np.column_stack((L+0*q,H*q)))[:,0].mean()
    bot=-L*uv(np.column_stack((L*q,0*q)))[:,1].mean();top=L*uv(np.column_stack((L*q,H+0*q)))[:,1].mean()
    a=2*np.pi*q;normal=np.column_stack((np.cos(a),np.sin(a)));xy=np.array([g['center_x'],g['center_y']])+D/2*normal
    cyl=-np.pi*D*(uv(xy)*normal).sum(1).mean()
    return {k:float(v) for k,v in {'inlet':qi,'outlet':qo,'target':U*H,
      'inout_percent':100*abs(qo-qi)/(U*H),'net_percent':100*abs(qo-qi+bot+top+cyl)/(U*H),
      'bottom_signed_percent':100*bot/(U*H),'top_signed_percent':100*top/(U*H),'cylinder_signed_percent':100*cyl/(U*H)}.items()}
for label,name in [('Soft','cfd_re20_diagnostic_10k'),('Hard','cfd_re20_hard_solid_10k')]:
    p=Path('results/classical')/name/'s42';c=json.loads((p/'config_used.json').read_text());m=json.loads((p/'metrics.json').read_text())
    net=FlowNet(c,torch.device('cpu'),torch.float32);net.load_state_dict(torch.load(p/'final.pt',map_location='cpu',weights_only=True));net.eval()
    with torch.no_grad():pred=net(torch.tensor(x,dtype=torch.float32)).numpy().astype(float)
    offset=float(np.sum(w*(pred[:,2]-truth[:,2])));pred[:,2]-=offset
    predictions[label]=pred;models[label]=net
    diag=deepcopy(c);diag['sampling']['interior']=8192
    pts=sample_bundle(diag,38171,'cpu',torch.float32)['interior']
    residuals=evaluate_pde_residuals(net,c,pts)
    forces={str(n):evaluate_force_coefficients(net,c,20,n) for n in [128,512,2048]}
    chosen={'validation':evaluate_reference(net,c,[20.],'cpu',torch.float32,fixed_re=True)['by_reynolds']['20'],
            'fluxes':fluxes(net,c),'residuals_8192':residuals,'forces_quadrature':forces}
    ck=torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=False)
    last=FlowNet(c,torch.device('cpu'),torch.float32);last.load_state_dict(ck['model']);last.eval()
    last_diag={'step':ck['step'],'validation':evaluate_reference(last,c,[20.],'cpu',torch.float32,fixed_re=True)['by_reynolds']['20'],
               'fluxes':fluxes(last,c),'forces':evaluate_force_coefficients(last,c,20,512)}
    rows=list(csv.DictReader((p/'history.csv').open()));histories[label]=rows
    vh=[json.loads(s) for s in (p/'validation_history.jsonl').read_text().splitlines()];validation_histories[label]=vh
    report['runs'][label]={'path':str(p),'selected_step':m['selected_step'],'training_seconds':m['training_seconds'],
         'selected':chosen,'last_step':last_diag,'pressure_gauge_offset':offset,'sha256':{f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['config_used.json','final.pt']}}
    print(label,'CD/CL',forces['2048']['cd'],forces['2048']['cl'],'flux',chosen['fluxes'],'PDE',residuals,flush=True)
(out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def decorate(ax):
    ax.add_patch(plt.Circle((.2,.2),.05,facecolor='white',edgecolor='black',lw=.7))
    ax.set(xlim=(0,2.2),ylim=(0,.41),aspect='equal');ax.set_xlabel('x [m]');ax.set_ylabel('y [m]')
fig,axes=plt.subplots(3,3,figsize=(15,6.4),layout='constrained')
for k,title in enumerate(['u/U','v/U','p/U² (gauge alinhado)']):
    arrays=[truth[:,k]/scales[k],predictions['Soft'][:,k]/scales[k],predictions['Hard'][:,k]/scales[k]]
    vmin=min(a.min() for a in arrays);vmax=max(a.max() for a in arrays)
    for j,(label,a) in enumerate(zip(['CFD exploratório','PINN Soft','PINN Hard'],arrays)):
        ax=axes[k,j];z=ax.scatter(x[:,0],x[:,1],c=a,s=6,cmap='coolwarm',vmin=vmin,vmax=vmax,rasterized=True);decorate(ax);ax.set_title(f'{label}: {title}')
    fig.colorbar(z,ax=axes[k,:],shrink=.8)
fig.suptitle('Campos nas mesmas 1.387 células de validação — Re20, seed42, checkpoints selecionados')
fig.savefig(out/'fields.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(3,2,figsize=(12,6.4),layout='constrained')
for k,title in enumerate(['|erro u|/U','|erro v|/U','|erro p|/U²']):
    vals={lab:np.abs(predictions[lab][:,k]-truth[:,k])/scales[k]*100 for lab in predictions}
    vmax=max(a.max() for a in vals.values())
    for j,(lab,a) in enumerate(vals.items()):
        ax=axes[k,j];z=ax.scatter(x[:,0],x[:,1],c=a,s=7,cmap='magma',vmin=0,vmax=vmax,rasterized=True);decorate(ax);ax.set_title(f'{lab}: {title} [%]')
    fig.colorbar(z,ax=axes[k,:],shrink=.8)
fig.suptitle('Erros locais normalizados — mesma escala por linha; validação espacial')
fig.savefig(out/'errors.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,3.5),layout='constrained')
for lab,rows in histories.items():
    axes[0].semilogy([int(r['step']) for r in rows],[float(r['total']) for r in rows],label=lab,lw=.6,alpha=.8)
    vh=validation_histories[lab];axes[1].semilogy([r['step'] for r in vh],[r['score'] for r in vh],label=lab,marker='.',lw=1)
    rr=report['runs'][lab]['selected']['residuals_8192'];v=[rr[k]['rmse'] for k in ['momentum_x','momentum_y','continuity']]
    xx=np.arange(3)+(-.18 if lab=='Soft' else .18);axes[2].bar(xx,v,width=.36,label=lab)
axes[0].set(title='Loss de treino (pré-update)',xlabel='Passos');axes[1].set(title='Score CFD de validação',xlabel='Passos')
axes[2].set(title='RMSE residual adimensional',xticks=np.arange(3),xticklabels=['Momento x','Momento y','Continuidade'],yscale='log')
for ax in axes:ax.legend();ax.grid(alpha=.2)
fig.savefig(out/'training_residuals.png',dpi=160);plt.close(fig)
print('SAVED',out)
