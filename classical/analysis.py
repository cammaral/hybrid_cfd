"""Read completed training/validation only; held-out test metrics are never read."""
import csv
import json
from pathlib import Path
import numpy as np


def runs(root):
    result=[]
    for path in sorted(Path(root).rglob('metrics.json')):
        m=json.loads(path.read_text())
        if m.get('status')!='completed' or 'physics_diagnostics' not in m:continue
        c=json.loads((path.parent/'config_used.json').read_text())
        result.append((path.parent,c,m))
    return result


def protocol(cfg):
    s=cfg['sampling'];t=cfg['training']
    # Different budgets are plotted in distinct panels/files.
    return f"steps{t['steps']}_n{s['interior']}_bc{'-'.join(str(s[k]) for k in ('inlet','outlet','walls','cylinder'))}"


def table_rows(root):
    rows=[];re_rows=[]
    for folder,c,m in runs(root):
        e=c.get('experiment',{});t=c['training'];model=c['model'];sampling=c['sampling']
        rs=m['physics_diagnostics'].get('by_reynolds',{})
        phys=np.mean([sum(v.get(k,0) for k in ('pde_u','pde_v','continuity')) for v in rs.values()]) if rs else None
        row={'folder':str(folder),'group':e.get('ablation_group','manual'),'variant':e.get('variant',folder.name),
             'stage':e.get('stage','unspecified'),'protocol':protocol(c),'mode':e['classical_mode'],
             'seed':t['seed'],'steps':t['steps'],'hidden':model['hidden'],'blocks':model['base_blocks'],
             'activation':model['activation'],'normalization':model.get('input_normalization','minmax'),
             'spatial':sampling.get('spatial','uniform'),'resample_every':sampling['resample_every'],
             're_collocation':c['problem']['reynolds']['collocation'],'data_per_re':c['data']['count_per_re'],
             'optimizer':t['optimizer'],'scheduler':t['scheduler'],'lbfgs_steps':t.get('lbfgs_steps',0),
             'lr':t['learning_rate'],'device':m['runtime']['device'],'dtype':m['runtime']['dtype'],
             'n_parameters':m['parameter_count'],'training_seconds':m['training_seconds'],
             'seconds_per_step':m.get('seconds_per_step'),'loss_evaluations':m.get('loss_evaluations'),
             'adaptive_candidate_points':m.get('adaptive_candidate_points'),
             'selected_step':m['selected_step'],'selection':m['checkpoint_selection'],
             'validation_score':m['validation']['score'] if m['has_complete_validation_cfd'] else None,
             'has_cfd':m['has_complete_validation_cfd'],'physics_residual_normalized':phys}
        rows.append(row)
        for re,v in m['validation']['by_reynolds'].items():
            r={'folder':str(folder),'group':row['group'],'variant':row['variant'],'seed':t['seed'],'reynolds':re,'available':v['available']}
            if v['available']:
                for name in ('u','v','p'):
                    r[f'relative_l2_{name}']=v['relative_l2'][name];r[f'nrmse_{name}']=v['nrmse'][name]
                    r[f'wake_nrmse_{name}']=v.get('wake',{}).get('nrmse',{}).get(name) if v.get('wake',{}).get('nrmse') else None
            re_rows.append(r)
    return rows,re_rows


def write_table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
