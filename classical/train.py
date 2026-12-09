"""Classical MLP baseline; exactly the same NS residual/sampling as the hybrid prototype.

Checkpoint selection is CFD-assisted when all requested validation snapshots exist.
Without CFD, model training works, but *no* quantitative physical validation is claimed.
"""
from __future__ import annotations
import csv
from copy import deepcopy
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from tqdm.auto import tqdm
from method.flow import FlowNet
from optimize.losses import KEYS, loss_parts
from optimize.trainer import device_and_dtype
from utils.config import validate, write_json
from utils.reference import path_for
from utils.sampling import sample_bundle
from classical.reference import evaluate_reference, get_training_data, reference_hash


def _save_atomic(obj, path):
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def make_run_config(common, experiment, mode='parametric', re=20., steps=None, lr=None,
                    width=None, blocks=None, seed=None, device=None, dtype=None,
                    interior=None, evaluate_every=None, extra=None):
    from utils.config import load
    cfg = load(common, experiment, extra)
    cfg['model']['method'] = 'MLP'
    cfg['model']['freeze_quantum'] = False
    cfg['scrambling']['enabled'] = False
    if mode not in ('fixed', 'parametric'):
        raise ValueError('mode must be fixed or parametric')
    cfg.setdefault('experiment', {})['classical_mode'] = mode
    if mode == 'fixed':
        lo, hi = cfg['problem']['reynolds']['range']
        if not lo <= float(re) <= hi:
            raise ValueError(f'Re={re} outside Reynolds range [{lo}, {hi}]')
        cfg['problem']['reynolds']['cfd_train'] = [float(re)]
        cfg['problem']['reynolds']['validation'] = [float(re)]
        cfg['problem']['reynolds']['test'] = [float(re)]
        cfg['problem']['reynolds']['collocation'] = 'train_discrete'
    changes = {'steps': steps, 'learning_rate': lr, 'seed': seed, 'device': device, 'dtype': dtype}
    for key, value in changes.items():
        if value is not None:
            cfg['training'][key] = value
    for key, value in [('hidden',width),('base_blocks',blocks)]:
        if value is not None:
            cfg['model'][key] = value
    if interior is not None: cfg['sampling']['interior'] = interior
    if evaluate_every is not None: cfg['training']['evaluate_every'] = evaluate_every
    cfg['training'].setdefault('evaluate_every', 500)
    cfg['training'].setdefault('checkpoint_every', 500)
    cfg['training'].setdefault('evaluate_physics', True)
    validate(cfg)
    for key in ('interior', 'inlet','outlet','walls','cylinder'):
        if int(cfg['sampling'][key]) < 1:
            raise ValueError(f'sampling.{key} should be >= 1')
    if int(cfg['training']['steps']) < 1:
        raise ValueError('steps should be >= 1')
    return cfg


def _bundle_for_step(cfg, step, seed, device, dtype):
    resample_every = int(cfg['sampling'].get('resample_every',0))
    epoch = (step-1)//resample_every if resample_every else 0
    # Identical collocation data for paired architectures/seeds, if desired:
    # depends on sampling.seed + epoch only, independent of network seed.
    return sample_bundle(cfg, int(cfg['sampling']['seed'])+epoch,device,dtype)


def _physics_diagnostics(net, cfg, device, dtype):
    if not cfg['training'].get('evaluate_physics', True):
        return {'available':False, 'reason':'disabled'}
    diag = deepcopy(cfg)
    diag['sampling'].update(interior=256, inlet=64, outlet=64, walls=64, cylinder=64)
    diag['data']['count_per_re'] = 0
    out={}
    net.eval()
    for re in sorted(set(cfg['problem']['reynolds']['cfd_train']+cfg['problem']['reynolds']['validation'])):
        diag['problem']['reynolds']['cfd_train'] = [re]
        diag['problem']['reynolds']['collocation'] = 'train_discrete'
        bundle = sample_bundle(diag, 9731, device, dtype)
        loss, terms = loss_parts(net, diag, bundle, data=None)
        out[f'{re:g}'] = {'total_normalized_mse':float(loss.detach().cpu()),
                          **{k:float(v.detach().cpu()) for k,v in terms.items()}}
        from evaluation.physics import evaluate_mass_balance,evaluate_force_coefficients
        out[f'{re:g}']['mass_balance']=evaluate_mass_balance(net,cfg,re)
        out[f'{re:g}']['forces']=evaluate_force_coefficients(net,cfg,re)
    return {'available':True, 'out_of_sample_seed':9731, 'by_reynolds':out,
            'note':'Independent collocation diagnostic only; not CFD error'}


def _checkpoint(net, opt, scheduler, cfg, step, best, elapsed, references):
    return {
        'model': net.state_dict(), 'optimizer':opt.state_dict(),
        'scheduler':scheduler.state_dict() if scheduler else None,
        'step':step,'total_steps':int(cfg['training']['steps']),
        'best':best,'elapsed':elapsed,
        'python_rng':random.getstate(), 'numpy_rng':np.random.get_state(),
        'torch_rng':torch.get_rng_state(), 'references':references,
    }


def _load_checkpoint(path, device):
    # This is our own trusted checkpoint, not an untrusted downloaded model.
    # RNG state is a CPU ByteTensor even when model training uses a GPU.
    # load_state_dict moves model/optimizer tensors to their existing devices.
    return torch.load(path,map_location='cpu',weights_only=False)


def run_classical(cfg, out, *, resume=False, require_cfd=False):
    cfg=deepcopy(validate(cfg))
    out=Path(out)
    fixed=cfg['experiment']['classical_mode']=='fixed'
    training=cfg['training']
    train_re=cfg['problem']['reynolds']['cfd_train']
    val_re=cfg['problem']['reynolds']['validation']
    test_re=cfg['problem']['reynolds']['test']
    # Held-out fields are not even hashed until the frozen final evaluation.
    requested=sorted(set(train_re+val_re))
    missing=[str(path_for(cfg['data']['directory'],v)) for v in requested
             if not path_for(cfg['data']['directory'],v).is_file()]
    if require_cfd and missing:
        raise FileNotFoundError('CFD required but missing: '+', '.join(missing))
    # Training cannot use supervision unless the correct CFD is present.
    if cfg['data']['count_per_re']!=0:
        missing_train=[r for r in train_re if not path_for(cfg['data']['directory'],r).is_file()]
        if missing_train: raise FileNotFoundError(f'CFD for supervised training absent: {missing_train}')
    ref_hashes=reference_hash(cfg['data']['directory'],requested)
    if cfg['data'].get('require_approved',False):
        from utils.reference import verify_provenance,load_snapshot
        for re in requested:
            path=path_for(cfg['data']['directory'],re)
            if path.exists():
                verify_provenance(path,cfg['problem']['geometry']);load_snapshot(path.parent,re)
    if resume:
        if cfg != json.loads((out/'config_used.json').read_text()):
            raise ValueError('Resume requires identical configuration, including total steps')
        if (out/'metrics.json').is_file() and json.loads((out/'metrics.json').read_text()).get('status')=='completed':
            if json.loads((out/'metrics.json').read_text())['reference_hashes']!=ref_hashes:
                raise ValueError('CFD reference changed since completed run')
            print('[CLASSICAL] Already completed; no change.')
            return json.loads((out/'metrics.json').read_text())
        if not (out/'checkpoint.pt').is_file() and not (out/'initial.pt').is_file():
            raise FileNotFoundError('No checkpoint or initial weights for --resume')
    else:
        if out.exists(): raise FileExistsError(f'{out} already exists; use a new --output or --resume')
        out.mkdir(parents=True,exist_ok=False)
    seed=int(training['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1,int(training.get('threads',1))))
    device,dtype=device_and_dtype(training)
    net=FlowNet(cfg,device,dtype)
    opt_cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[training.get('optimizer','adam').lower()]
    opt=opt_cls(net.parameters(), lr=float(training['learning_rate']),
                weight_decay=float(training.get('weight_decay',0)))
    from classical.strategies import make_scheduler
    scheduler=make_scheduler(opt,training)
    if not resume:
        write_json(out/'config_used.json',cfg)
        _save_atomic(net.state_dict(),out/'initial.pt')
    data = get_training_data(cfg,fixed,device,dtype)
    best={'step':None,'score':None}
    effective_weights=dict(cfg['loss_weights'])
    balance=training.get('loss_balance',{'method':'fixed'})
    if balance.get('method','fixed') not in ('fixed','gradient_ema'):
        raise ValueError('Unknown loss_balance method')
    loss_evaluations=0; adaptive_candidates=0; cached_bundle=None; cached_epoch=-1
    start=1; previous_seconds=0.0
    if resume:
        if (out/'checkpoint.pt').is_file():
            state=_load_checkpoint(out/'checkpoint.pt',device)
        else:
            # An interruption before the first checkpoint can restart from the
            # saved initialization; preserve the interrupted history below.
            net.load_state_dict(torch.load(out/'initial.pt',map_location='cpu',weights_only=True))
            state=_checkpoint(net,opt,scheduler,cfg,0,best,0.,ref_hashes)
            print('[CLASSICAL] No checkpoint yet; restarting from saved initial weights.',flush=True)
        if state['references']!=ref_hashes:raise ValueError('CFD reference changed; refusing unsafe resume')
        if int(state['total_steps'])!=int(training['steps']):raise ValueError('Changing total steps on resume is not supported')
        start=int(state['step'])+1;best=state['best'];previous_seconds=float(state['elapsed'])
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        if scheduler: scheduler.load_state_dict(state['scheduler'])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        effective_weights=state.get('effective_weights',effective_weights)
        loss_evaluations=state.get('loss_evaluations',0)
        adaptive_candidates=state.get('adaptive_candidates',0)
        if state.get('bundle') is not None:
            cached_bundle={k:v.to(device=device,dtype=dtype) for k,v in state['bundle'].items()}
            cached_epoch=state['bundle_epoch']
        # Remove uncheckpointed rows after an interrupted append, never duplicate steps.
        for filename,step_key in [('history.csv','step')]:
            path=out/filename
            if path.exists():
                with path.open() as f: reader=csv.DictReader(f); names=reader.fieldnames; rows=list(reader)
                if any(int(r[step_key])>=start for r in rows):
                    import shutil
                    shutil.copy2(path,out/f'history_interrupted_{time.time_ns()}.csv')
                with path.open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=names);writer.writeheader()
                    writer.writerows(r for r in rows if int(r[step_key])<start)
        vh=out/'validation_history.jsonl'
        if vh.exists():
            vh.write_text(''.join(line+'\n' for line in vh.read_text().splitlines() if json.loads(line)['step']<start))
    train_steps=int(training['steps']); every=int(training.get('evaluate_every',500))
    log_every=int(training.get('log_every',100));save_every=int(training.get('checkpoint_every',500))
    fields=['step','total',*KEYS,'lr','grad_norm','loss_evaluations','adaptive_candidates',*[f'weight_{k}' for k in KEYS]]
    hist=out/'history.csv';new_file=not hist.exists()
    # Validation requires *all* specified Re, not merely whichever files happen to exist.
    val_complete=all(path_for(cfg['data']['directory'],r).is_file() for r in val_re)
    if not val_complete:
        print('[AVISO] Validação CFD indisponível: os arquivos de referência faltam. O treino é physics-only; NÃO há comprovação de acurácia CFD.',flush=True)
    print(f'[CLASSICAL] mode={cfg["experiment"]["classical_mode"]} Re_train={train_re} Re_val={val_re} '+
          f'width={cfg["model"]["hidden"]} depth={cfg["model"]["base_blocks"]} seed={seed} device={device}',flush=True)
    t0=time.perf_counter();latest=None
    with hist.open('a' if resume else 'w', newline='') as f, tqdm(
        range(start,train_steps+1), total=train_steps, initial=start-1,
        desc=out.name, unit='passo', dynamic_ncols=True,
    ) as progress:
        writer=csv.DictWriter(f,fieldnames=fields)
        if new_file: writer.writeheader()
        for step in progress:
            net.train()
            re_every=int(cfg['sampling'].get('resample_every',0))
            epoch=(step-1)//re_every if re_every else 0
            adaptive=cfg['sampling'].get('spatial')=='residual_adaptive'
            adapt_every=int(cfg['sampling'].get('adaptive_every',200))
            if adaptive and (cached_bundle is None or (step>1 and (step-1)%adapt_every==0)):
                from classical.strategies import adaptive_bundle
                cached_bundle,n_candidates=adaptive_bundle(net,cfg,step,device,dtype)
                adaptive_candidates+=n_candidates;cached_epoch=epoch
            elif not adaptive and (cached_bundle is None or epoch!=cached_epoch):
                cached_bundle=_bundle_for_step(cfg,step,seed,device,dtype)
                cached_epoch=epoch
            bundle=cached_bundle
            opt.zero_grad(set_to_none=True)
            loss, parts=loss_parts(net,cfg,bundle,data)
            loss_evaluations+=1
            if balance.get('method')=='gradient_ema':
                from classical.strategies import balanced_weights
                if step==1 or (step-1)%int(balance.get('every',100))==0:
                    effective_weights=balanced_weights(parts,net,cfg['loss_weights'],effective_weights,balance)
                loss=sum(effective_weights[k]*v for k,v in parts.items())
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f'Nonfinite loss step {step}')
            loss.backward()
            grad_norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=float('inf')).detach().cpu())
            if not np.isfinite(grad_norm):
                raise FloatingPointError(f'Nonfinite gradient step {step} on {device}')
            opt.step()
            if scheduler: scheduler.step()
            row={'step':step,'total':float(loss.detach().cpu()),'lr':float(opt.param_groups[0]['lr']),
                 'grad_norm':grad_norm,'loss_evaluations':loss_evaluations,'adaptive_candidates':adaptive_candidates}
            row.update({k:float(v.detach().cpu()) for k,v in parts.items()})
            row.update({f'weight_{k}':effective_weights[k] for k in KEYS})
            writer.writerow(row);latest=row
            progress.set_postfix(loss=f'{row["total"]:.4g}', grad=f'{grad_norm:.3g}',
                                 lr=f'{row["lr"]:.3g}', refresh=False)
            if step==1 or step==train_steps or (log_every and step%log_every==0):
                f.flush()
            if val_complete and (step==train_steps or (every and step%every==0)):
                net.eval()
                score=evaluate_reference(net,cfg,val_re,device,dtype,split='validation',fixed_re=fixed,strict=True)
                with (out/'validation_history.jsonl').open('a') as vf:
                    vf.write(json.dumps({'step':step,**score},allow_nan=False)+'\n')
                if best['score'] is None or score['score']<best['score']:
                    best={'score':score['score'],'step':step}
                    _save_atomic({'model':deepcopy(net.state_dict()), 'step':step,'score':score['score']},out/'best.pt')
            if step==train_steps or (save_every and step%save_every==0):
                f.flush()
                elapsed=previous_seconds+time.perf_counter()-t0
                state=_checkpoint(net,opt,scheduler,cfg,step,best,elapsed,ref_hashes)
                state.update(effective_weights=effective_weights,loss_evaluations=loss_evaluations,
                             adaptive_candidates=adaptive_candidates,bundle_epoch=cached_epoch,
                             bundle={k:v.detach().cpu() for k,v in cached_bundle.items()})
                _save_atomic(state,out/'checkpoint.pt')
    adam_seconds=previous_seconds+time.perf_counter()-t0
    from classical.refinement import refine
    loss_evaluations+=refine(net,cfg,cached_bundle,data,out,effective_weights,best,
                             _save_atomic,device,dtype,val_complete)
    optimization_seconds=previous_seconds+time.perf_counter()-t0
    # Reload selected best weights, if CFD validation was possible.
    if best['step'] is not None:
        selected=_load_checkpoint(out/'best.pt',device)
        net.load_state_dict(selected['model'])
    net.eval()
    _save_atomic(net.state_dict(),out/'final.pt')
    val=evaluate_reference(net,cfg,val_re,device,dtype,split='validation',fixed_re=fixed)
    phys=_physics_diagnostics(net,cfg,device,dtype)
    result={
        'status':'completed', 'experiment':'classical_'+cfg['experiment']['classical_mode'],
        'step':train_steps,'selected_step':best['step'] if best['step'] is not None else train_steps,
        'checkpoint_selection':'CFD_validation' if best['step'] is not None else 'last_step_no_CFD',
        'has_complete_validation_cfd':val_complete,
        'cfd_comparison_performed':val_complete,
        'physically_validated':False,  # accuracy thresholds/mesh convergence not established automatically
        'reference_hashes':ref_hashes,
        'training_reynolds':train_re, 'validation_reynolds':val_re,
        'heldout_test_reynolds':test_re,
        'training_seconds':optimization_seconds,
        'total_wall_seconds':previous_seconds+time.perf_counter()-t0,
        'seconds_per_step':adam_seconds/train_steps,
        'lbfgs_seconds':optimization_seconds-adam_seconds,
        'lbfgs_steps':int(training.get('lbfgs_steps',0)),
        'loss_evaluations':loss_evaluations,'adaptive_candidate_points':adaptive_candidates,
        'effective_loss_weights':effective_weights,
        'selection_metric':'Mean over validation Re of mean volume-weighted squared errors in u/U, v/U, gauge-aligned p/U^2; equal dimensionless component weights',
        'parameter_count':sum(v.numel() for v in net.parameters()),
        'loss_final_step':latest['total'] if latest is not None else None,
        'validation':val,'physics_diagnostics':phys,
        'missing_cfd':missing,'runtime':{'device':str(device),'dtype':str(dtype),'torch':torch.__version__,'numpy':np.__version__,'seed':seed,'threads':torch.get_num_threads(),
                   'peak_device_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                   'device_allocated_memory_bytes':torch.cuda.memory_allocated(device) if device.type=='cuda' else (torch.mps.current_allocated_memory() if device.type=='mps' else None)},
        'note':'Validation is CFD-assisted when available. Tests remain held out until --final-test. Physical diagnostics are independent collocation, not CFD truth.'
    }
    write_json(out/'metrics.json',result)
    print('SAVED',out,flush=True)
    return result


def final_test(out,*,device_override=None,selection=None):
    out=Path(out)
    meta=json.loads((out/'metrics.json').read_text())
    if meta['status']!='completed':raise RuntimeError('Only completed runs can be finally tested')
    if (out/'test_metrics.json').exists():raise FileExistsError('Test already evaluated; do not repeatedly consult the held-out test')
    cfg=json.loads((out/'config_used.json').read_text())
    if cfg['experiment']['classical_mode']=='parametric':
        if selection is None:raise ValueError('Parametric final test requires --selection frozen_manifest.json')
        import hashlib
        frozen=json.loads(Path(selection).read_text())
        row=frozen.get('runs',{}).get(str(out.resolve()))
        if row is None or row['weights_sha256']!=hashlib.sha256((out/'final.pt').read_bytes()).hexdigest() or row['config_sha256']!=hashlib.sha256((out/'config_used.json').read_bytes()).hexdigest():
            raise ValueError('Model/config do not match frozen selection')
    res=cfg['problem']['reynolds']['test']
    # Never permit silently changed reference files.
    # Test reference hashes are first recorded here, after selection is frozen.
    test_hashes=reference_hash(cfg['data']['directory'],res)
    if any(v is None for v in test_hashes.values()):
        raise FileNotFoundError('Final test requires every held-out CFD reference')
    for key,value in test_hashes.items():
        if key in meta['reference_hashes'] and meta['reference_hashes'][key]!=value:
            raise ValueError('Reference hashes changed since training')
    if device_override:cfg['training']['device']=device_override
    device,dtype=device_and_dtype(cfg['training'])
    net=FlowNet(cfg,device,dtype)
    state=torch.load(out/'final.pt',map_location=device,weights_only=True)
    net.load_state_dict(state);net.eval()
    if cfg['data'].get('require_approved',False):
        from utils.reference import verify_provenance
        for re in res:verify_provenance(path_for(cfg['data']['directory'],re),cfg['problem']['geometry'])
    with (out/'test_evaluation_started.json').open('x') as f:
        json.dump({'reference_hashes':test_hashes,'selection':str(selection)},f)
    vals=evaluate_reference(net,cfg,res,device,dtype,split='test',
                            fixed_re=cfg['experiment']['classical_mode']=='fixed',strict=True)
    vals['reference_hashes']=test_hashes
    write_json(out/'test_metrics.json',vals)
    return vals
