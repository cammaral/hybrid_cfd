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


def render_completed_run(folder):
    """Render one finished run for the notebook, without opening model/test data."""
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    folder=Path(folder)
    metrics=json.loads((folder/'metrics.json').read_text())
    if metrics.get('status')!='completed':raise ValueError('Notebook accepts completed runs only')
    config=json.loads((folder/'config_used.json').read_text())
    history=pd.read_csv(folder/'history.csv')
    variant=config.get('experiment',{}).get('variant',folder.name)
    seed=config['training']['seed']
    fig,axes=plt.subplots(1,2,figsize=(12,3.5))
    axes[0].plot(history['step'],history['total']);axes[0].set_title(f'{variant} — seed {seed}')
    axes[0].set(xlabel='Passo Adam',ylabel='Loss total',yscale='log')
    for key in ('pde_u','pde_v','continuity','inlet','outlet','walls','cylinder','data_u','data_v','data_p'):
        if key in history and history[key].notna().any():axes[1].plot(history['step'],history[key],label=key,lw=.8)
    axes[1].set(xlabel='Passo Adam',ylabel='MSE por componente',yscale='log');axes[1].legend(fontsize=6,ncol=3)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=120);plt.close(fig)
    summary={'variante':variant,'seed':seed,'passos':metrics['step'],'loss final':metrics['loss_final_step'],
             'segundos':metrics['training_seconds'],'parâmetros':metrics['parameter_count'],
             'validação CFD':metrics['has_complete_validation_cfd']}
    return pd.DataFrame([summary]).to_html(index=False),buffer.getvalue()


def append_completed_notebook(folder,notebook):
    """Idempotent event-driven notebook update at the end of a training run."""
    import base64
    import nbformat
    folder=Path(folder).resolve();notebook=Path(notebook)
    document=nbformat.read(notebook,as_version=4)
    identifier=str(folder)
    if any(cell.metadata.get('completed_run')==identifier for cell in document.cells):return
    root=Path(__file__).resolve().parents[1]
    html,png=render_completed_run(folder)
    code=("from classical.analysis import render_completed_run\n"
          f"run_folder = ROOT / {str(folder.relative_to(root))!r}\n"
          "summary_html, figure_png = render_completed_run(run_folder)\n"
          "display(HTML(summary_html))\ndisplay(Image(data=figure_png))")
    cell=nbformat.v4.new_code_cell(code,metadata={'completed_run':identifier})
    cell.outputs=[nbformat.v4.new_output('display_data',data={'text/html':html}),
                  nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(png).decode()})]
    config=json.loads((folder/'config_used.json').read_text())
    document.cells.extend([nbformat.v4.new_markdown_cell(f'### Concluído: {folder.parent.name} — seed {config["training"]["seed"]}'),cell])
    temporary=notebook.with_suffix('.tmp.ipynb');nbformat.write(document,temporary);temporary.replace(notebook)
