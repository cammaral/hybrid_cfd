"""Reproducible PINN training, paired frozen/trainable, scheduler and CFD evaluation."""
from __future__ import annotations
from pathlib import Path
import csv, random, time
import numpy as np
import torch
from tqdm.auto import tqdm
from method.flow import FlowNet
from optimize.losses import KEYS,loss_parts
from utils.config import validate,write_json
from utils.reference import evaluate,training_data
from utils.sampling import sample_bundle
from utils.scrambling import measure
from utils.device import pick_torch_device,synchronize_device


def device_and_dtype(training):
    preferred=str(training.get('device','auto')).lower()
    device=pick_torch_device(preferred)
    if preferred in ('cpu','cuda','mps') and device.type!=preferred:
        raise RuntimeError(f'Requested {preferred}, but selected {device}. Refusing silent fallback.')
    dtype=getattr(torch,training.get('dtype','float32'))
    if device.type=='mps' and dtype==torch.float64:
        raise ValueError('MPS does not support float64/complex128; use float32')
    return device,dtype


def train(cfg,out,smoke=False):
    cfg=validate(cfg)
    out=Path(out)
    if out.exists():
        raise FileExistsError(f'{out} exists. Never overwrite an experiment; move it manually.')
    cfg=__import__('copy').deepcopy(cfg)
    if smoke:
        cfg['training'].update(steps=2,log_every=1,checkpoint_every=1)
        cfg['sampling'].update(interior=4,inlet=4,outlet=4,walls=4,cylinder=4)
        cfg['data']['count_per_re']=0
    t=cfg['training']; seed=int(t['seed'])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1,int(t.get('threads',1))))
    device,dtype=device_and_dtype(t)
    net=FlowNet(cfg,device,dtype)
    out.mkdir(parents=True)
    write_json(out/'config_used.json',cfg)
    torch.save(net.state_dict(),out/'initial.pt')
    counts={'total':sum(p.numel() for p in net.parameters()),
            'trainable':sum(p.numel() for p in net.parameters() if p.requires_grad),
            'quantum':0 if net.quantum_layer is None else net.quantum_layer.weights.numel()}
    score0=None; score_end=None
    if net.quantum_layer is not None and cfg['scrambling']['enabled']:
        score0=measure(net.quantum_layer,cfg['scrambling']['readout'])
    data_numpy=training_data(cfg)
    data=None
    if data_numpy is not None:
        data=tuple(torch.as_tensor(v,dtype=dtype,device=device) for v in data_numpy)
    optimizer_name=str(t.get('optimizer','adam')).lower()
    opt_cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}.get(optimizer_name)
    if opt_cls is None:raise ValueError('optimizer must be adam or adamw')
    opt=opt_cls((p for p in net.parameters() if p.requires_grad),lr=float(t['learning_rate']))
    schedule=str(t.get('scheduler','none')).lower()
    if schedule not in ('none','cosine'):raise ValueError('scheduler must be cosine or none')
    scheduler=(torch.optim.lr_scheduler.CosineAnnealingLR(opt,int(t['steps']),
               eta_min=float(t.get('min_learning_rate',0))) if schedule=='cosine' else None)
    bundle=None;last_loss=None; t0=time.perf_counter()
    scramble_series=[]
    if score0 is not None:
        scramble_series.append({'step':0,'operator_size':score0['operator_size']})
    fields=['step','total',*KEYS,'lr']
    with (out/'history.csv').open('w',newline='') as f, tqdm(
        range(1,int(t['steps'])+1), total=int(t['steps']),
        desc=out.name, unit='passo', dynamic_ncols=True,
    ) as progress:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for step in progress:
            if bundle is None or (step>1 and cfg['sampling']['resample_every'] and
                                  (step-1)%int(cfg['sampling']['resample_every'])==0):
                bundle=sample_bundle(cfg,int(cfg['sampling']['seed'])+seed*100003+step,
                                    device,dtype)
            opt.zero_grad(set_to_none=True)
            loss,parts=loss_parts(net,cfg,bundle,data)
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss at step {step}')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in net.parameters()):
                raise FloatingPointError(f'Non-finite gradient at step {step} on {device}')
            opt.step()
            if scheduler is not None:scheduler.step()
            row={'step':step,'total':float(loss.detach().cpu()),'lr':opt.param_groups[0]['lr']}
            row.update({k:float(v.detach().cpu()) for k,v in parts.items()})
            writer.writerow(row)
            last_loss=row['total']
            progress.set_postfix(loss=f'{last_loss:.5g}', lr=f'{row["lr"]:.3g}', refresh=False)
            log_every=int(t['log_every'])
            if step==1 or (log_every and step%log_every==0) or step==t['steps']:
                f.flush()
            every=int(cfg['scrambling'].get('compute_every',0))
            if every>0 and score0 is not None and step%every==0:
                sc=measure(net.quantum_layer,cfg['scrambling']['readout'])
                scramble_series.append({'step':step,'operator_size':sc['operator_size']})
            if t['checkpoint_every'] and step%int(t['checkpoint_every'])==0:
                torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),
                            'step':step},out/'checkpoint.pt')
    synchronize_device(device)
    elapsed=time.perf_counter()-t0
    torch.save(net.state_dict(),out/'final.pt')
    if net.quantum_layer is not None and cfg['scrambling']['enabled']:
        score_end=measure(net.quantum_layer,cfg['scrambling']['readout'])
        if not scramble_series or scramble_series[-1]['step']!=int(t['steps']):
            scramble_series.append({'step':int(t['steps']), 'operator_size':score_end['operator_size']})
        with (out/'scrambling_history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['step','operator_size']);w.writeheader()
            w.writerows(scramble_series)
    reference=cfg['data']['directory']; rs=cfg['problem']['reynolds']
    results={'validation':evaluate(net,reference,rs['validation'],device,dtype)}
    if t.get('evaluate_test',False):
        results['test']=evaluate(net,reference,rs['test'],device,dtype)
    else:
        results['test']={}  # Final held-out test: run_evaluate.py only
    metrics={
        'status':'completed', 'step':int(t['steps']), 'loss_final':last_loss,
        'seconds':elapsed,'parameter_count':counts,
        'runtime':{'device':str(device),'dtype':str(dtype),'torch_version':torch.__version__},
        'method':cfg['model']['method'],
        'frozen':bool(cfg['model'].get('freeze_quantum',False)),
        'range_pattern':cfg['model'].get('range_pattern'),
        'ranges':net.ranges,
        'entanglement_edges':net.entanglement_edges,
        'cnot_count':sum(len(e) for e in net.entanglement_edges) if net.entanglement_edges else 0,
        'scrambling_initial':score0,'scrambling_final':score_end,
        **results,
    }
    write_json(out/'metrics.json',metrics)
    print(f'Saved: {out}',flush=True)
    return metrics
