"""Summarise perturbation ensembles: chaotic noise floor vs arm differences.

Each arm is represented by its runs under tiny first-BA perturbations. For every
metric we report mean, standard deviation, min/max and a Welch t statistic for
the arm difference. Read-only over saved evaluation.json files.
"""
import json
from pathlib import Path
import sys

import numpy as np

METRICS = [('metrics', 'ate_rmse_m', 'aligned'), ('metrics', 'raw_ate_rmse_m', 'raw'),
           ('metrics', 'translation_percent', 'trans%'), ('metrics', 'rotation_deg_per_m', 'rot'),
           ('online_metrics', 'ate_rmse_m', 'online aligned'), ('online_metrics', 'raw_ate_rmse_m', 'online raw')]


def load(folder):
    e = json.loads((folder / 'evaluation.json').read_text())
    return {label: e[group][key] for group, key, label in METRICS} | {'lost': e['lost_frames']}


def main(root, *specs):
    root = Path(root)
    out = {}
    for spec in specs:  # arm_label=prefix1,prefix2,...;case-suffix
        label, rest = spec.split('=')
        prefixes, suffix = rest.split(';')
        runs = [load(root / f'{p}-{suffix}') for p in prefixes.split(',') if (root / f'{p}-{suffix}' / 'evaluation.json').exists()]
        out[label] = runs
    labels = list(out)
    print('runs per arm:', {k: len(v) for k, v in out.items()})
    for _, _, name in METRICS + [(None, None, 'lost')]:
        cells = []
        for label in labels:
            values = np.array([r[name] for r in out[label]], float)
            cells.append(f'{label}: {values.mean():.4g}±{values.std(ddof=1) if len(values) > 1 else 0:.2g} '
                         f'[{values.min():.4g},{values.max():.4g}]')
        if len(labels) == 2 and all(len(out[l]) > 1 for l in labels):
            a, b = (np.array([r[name] for r in out[l]], float) for l in labels)
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            change = (b.mean() - a.mean()) / abs(a.mean()) * 100 if a.mean() else float('nan')
            cells.append(f'diff {change:+.1f}% t={((b.mean() - a.mean()) / se) if se > 0 else float("nan"):+.2f}')
        print(f'{name:15s} ' + ' | '.join(cells))


if __name__ == '__main__':
    main(*sys.argv[1:])
