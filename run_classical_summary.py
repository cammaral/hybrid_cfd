#!/usr/bin/env python3
"""Validation-only tables, per-Re errors and seed statistics by matched budget."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from classical.analysis import table_rows,write_table


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('results/classical_ablations'))
    p.add_argument('--output',type=Path,default=Path('results/classical_ablations/summary.csv'))
    a=p.parse_args(argv);rows,res=table_rows(a.root)
    write_table(a.output,rows);write_table(a.output.with_name(a.output.stem+'_by_re.csv'),res)
    groups=defaultdict(list)
    for r in rows:groups[(r['group'],r['variant'],r['protocol'],r['stage'],r['device'],r['dtype'])].append(r)
    statistics=[]
    for keys,items in groups.items():
        row=dict(zip(('group','variant','protocol','stage','device','dtype'),keys));row['n_seeds']=len(items)
        for k in ('validation_score','training_seconds','physics_residual_normalized'):
            values=[r[k] for r in items if r[k] is not None]
            row.update({k+'_mean':float(np.mean(values)) if values else None,
                        k+'_median':float(np.median(values)) if values else None,
                        k+'_std':float(np.std(values,ddof=1)) if len(values)>1 else None})
        statistics.append(row)
    write_table(a.output.with_name(a.output.stem+'_seed_stats.csv'),statistics)
    print(f'Saved {len(rows)} runs; {len(res)} per-Re rows: {a.output}')

if __name__=='__main__':main()
