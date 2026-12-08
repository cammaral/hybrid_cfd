"""Configuration handling in the original BSE common.yaml + experiment.yaml style."""
from __future__ import annotations
from pathlib import Path
from copy import deepcopy
import json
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
    if not (1 <= m['n_qubits'] <= 8):
        raise ValueError('Use 1..8 qubits in exact statevector study')
    if cfg['scrambling']['enabled'] and m['n_qubits']>cfg['scrambling']['max_qubits_exact']:
        raise ValueError('n_qubits exceeds exact operator-size limit')
    if p['reynolds']['range'][0] <= 0 or p['reynolds']['range'][0] >= p['reynolds']['range'][1]:
        raise ValueError('invalid Reynolds range')
    if p['geometry']['diameter'] <= 0:
        raise ValueError('invalid cylinder diameter')
    return cfg


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))
