"""Configuration handling in the original BSE common.yaml + experiment.yaml style."""
from __future__ import annotations
from pathlib import Path
from copy import deepcopy
import json
import math
import yaml


def deep_update(target, override):
    for key, value in override.items():
        if isinstance(value,dict) and isinstance(target.get(key),dict):
            deep_update(target[key],value)
        else:
            target[key]=deepcopy(value)
    return target


def load(common='configs/common.yaml', experiment='configs/experiment.yaml', extra=None):
    a=yaml.safe_load(Path(common).read_text()) or {}
    b=yaml.safe_load(Path(experiment).read_text()) or {}
    deep_update(a,b)
    if extra:
        deep_update(a,yaml.safe_load(Path(extra).read_text()) or {})
    return a


def validate(cfg):
    m=cfg['model']; p=cfg['problem']; t=cfg['training']
    if p.get('pressure') != 'kinematic':
        raise ValueError('OpenFOAM incompressible pressure must be kinematic')
    if t['dtype'] not in ('float32','float64'):
        raise ValueError('dtype must be float32 or float64')
    if m['method'].upper() not in ('MLP','HSWAP'):
        raise ValueError('method must be MLP or HSWAP')
    if m['method'].upper() == 'HSWAP' and not (1 <= m['n_qubits'] <= 8):
        raise ValueError('Use 1..8 qubits in exact statevector study')
    if cfg['scrambling']['enabled'] and m['n_qubits']>cfg['scrambling']['max_qubits_exact']:
        raise ValueError('n_qubits exceeds exact operator-size limit')
    if p['reynolds']['range'][0] <= 0 or p['reynolds']['range'][0] >= p['reynolds']['range'][1]:
        raise ValueError('invalid Reynolds range')
    if p['geometry']['diameter'] <= 0:
        raise ValueError('invalid cylinder diameter')
    rs=p['reynolds'];groups=[set(rs[k]) for k in ('cfd_train','validation','test')]
    lo,hi=rs['range']
    if any(not group or any(not math.isfinite(r) or not lo<=r<=hi for r in group) for group in groups):
        raise ValueError('Reynolds groups must be nonempty and inside the configured range')
    if cfg.get('experiment',{}).get('classical_mode')!='fixed' and any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('Parametric training/validation/test Reynolds must be disjoint')
    if rs['collocation'] not in ('train_discrete','uniform'):raise ValueError('Invalid Re collocation')
    n=cfg['data']['count_per_re']
    if n!='all' and (type(n) is not int or n<0):raise ValueError('count_per_re must be nonnegative integer or all')
    if int(t['steps'])<1 or float(t['learning_rate'])<=0:raise ValueError('Invalid training budget/learning rate')
    if any(not math.isfinite(float(v)) or float(v)<0 for v in cfg['loss_weights'].values()):raise ValueError('Loss weights must be finite and nonnegative')
    s=cfg['sampling']
    if s.get('spatial','uniform') not in ('uniform','focused','residual_adaptive'):raise ValueError('Invalid spatial sampling')
    if int(s.get('adaptive_every',200))<1 or int(s.get('candidate_factor',4))<1:raise ValueError('Invalid adaptive sampling budget')
    if t.get('optimizer','adam') not in ('adam','adamw'):raise ValueError('optimizer must be adam or adamw')
    if t.get('scheduler','none') not in ('none','cosine','step','exponential'):
        raise ValueError('scheduler must be none, cosine, step or exponential')
    return cfg


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))
