"""Optional ablation strategies; base PDE and boundary definitions are unchanged."""
import math
import torch
from equation.navier_stokes import residual
from utils.sampling import sample_bundle


def balanced_weights(parts, net, base, previous, settings):
    """Clipped EMA of inverse component gradient norms (a controlled variant)."""
    parameters=[p for p in net.parameters() if p.requires_grad]
    norms={}
    for key,term in parts.items():
        if not term.requires_grad or base[key]==0: continue
        grads=torch.autograd.grad(term,parameters,retain_graph=True,allow_unused=True)
        norm=torch.sqrt(sum(g.detach().square().sum() for g in grads if g is not None))
        norms[key]=float(norm.detach().cpu())
    finite=[n for n in norms.values() if math.isfinite(n) and n>1e-12]
    if not finite: return previous
    target=sum(finite)/len(finite); beta=float(settings.get('ema',.9))
    result=dict(previous)
    for key,n in norms.items():
        if not math.isfinite(n):raise FloatingPointError(f'Nonfinite component gradient {key}')
        factor=min(float(settings.get('max_factor',10)),max(float(settings.get('min_factor',.1)),target/max(n,1e-12)))
        result[key]=beta*previous[key]+(1-beta)*float(base[key])*factor
    return result


def adaptive_bundle(net,cfg,step,device,dtype):
    """Replace interior with fixed-budget residual-adaptive samples, retain BC budget.

    Half uniform exploration, half largest residual candidates. This is a
    replacement strategy, not growing RAR; candidate PDE cost is recorded.
    """
    seed=int(cfg['sampling']['seed'])+step
    bundle=sample_bundle(cfg,seed,device,dtype)
    n=int(cfg['sampling']['interior']); factor=int(cfg['sampling'].get('candidate_factor',4))
    from copy import deepcopy
    candidate_cfg=deepcopy(cfg);candidate_cfg['sampling']['interior']=n*factor
    candidates=sample_bundle(candidate_cfg,seed+100000,device,dtype)['interior']
    scores=[]
    with torch.enable_grad():
        for batch in candidates.split(256):
            scores.append(residual(net,batch,cfg['problem']['geometry']).detach().square().sum(-1))
    scores=torch.cat(scores)
    chosen=torch.topk(scores,n-n//2).indices
    bundle['interior']=torch.cat((bundle['interior'][:n//2],candidates[chosen])).detach()
    return bundle,len(candidates)
