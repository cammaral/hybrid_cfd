"""Optional deterministic fixed-batch L-BFGS after Adam; closure cost is explicit."""
import csv
import json
import time
import torch
from tqdm.auto import tqdm
from optimize.losses import loss_parts
from classical.reference import evaluate_reference


def refine(net,cfg,bundle,data,out,weights,best,save,device,dtype,val_complete):
    t=cfg['training'];steps=int(t.get('lbfgs_steps',0));evaluations=0
    if not steps:return 0
    opt=torch.optim.LBFGS(net.parameters(),lr=float(t.get('lbfgs_lr',1.)),
                          max_iter=int(t.get('lbfgs_max_iter',5)),
                          history_size=int(t.get('lbfgs_history_size',10)),line_search_fn='strong_wolfe')
    with (out/'lbfgs_history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','loss','closure_evaluations','seconds']);writer.writeheader()
        started=time.perf_counter()
        for j in tqdm(range(1,steps+1),desc=f'{out.name} L-BFGS',unit='passo',dynamic_ncols=True):
            latest={}
            def closure():
                nonlocal evaluations
                opt.zero_grad(set_to_none=True)
                _,parts=loss_parts(net,cfg,bundle,data)
                loss=sum(weights[k]*v for k,v in parts.items())
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite L-BFGS loss')
                loss.backward();evaluations+=1
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                    raise FloatingPointError('Nonfinite L-BFGS gradient')
                latest['loss']=float(loss.detach().cpu());return loss
            opt.step(closure)
            writer.writerow({'step':j,'loss':latest['loss'],'closure_evaluations':evaluations,'seconds':time.perf_counter()-started});f.flush()
            if val_complete:
                score=evaluate_reference(net,cfg,cfg['problem']['reynolds']['validation'],device,dtype,
                                         fixed_re=cfg['experiment']['classical_mode']=='fixed',strict=True)
                step=int(t['steps'])+j
                with (out/'validation_history.jsonl').open('a') as vf:
                    vf.write(json.dumps({'step':step,'stage':'lbfgs',**score},allow_nan=False)+'\n')
                if best['score'] is None or score['score']<best['score']:
                    best.update(score=score['score'],step=step)
                    save({'model':net.state_dict(),'step':step,'score':score['score']},out/'best.pt')
    return evaluations
