"""Ensemble accuracy gate: compare arms against the chaotic noise floor.

Single runs differ by 5-24% under a 1e-9 m perturbation, so a per-run 2%
gate cannot separate candidates. This gate compares perturbation ensembles:
for each metric (lower is better) it reports the mean change and a one-sided
Welch t statistic. Declared decision rule (fixed before use):

* ``improves``  : mean lower by >2% AND t <= -2
* ``regresses`` : mean higher by >2% AND t >= +2
* otherwise     : ``indistinguishable``
A candidate is accepted only if no metric regresses, no run loses frames that
the control never loses, and at least one primary metric improves.
"""
import json
from pathlib import Path
import sys

import numpy as np

METRICS = [('metrics', 'ate_rmse_m', 'aligned'), ('metrics', 'raw_ate_rmse_m', 'raw'),
           ('metrics', 'translation_percent', 'trans%'), ('metrics', 'rotation_deg_per_m', 'rot'),
           ('online_metrics', 'ate_rmse_m', 'online aligned'), ('online_metrics', 'raw_ate_rmse_m', 'online raw'),
           ('online_metrics', 'translation_percent', 'online trans%'),
           ('online_metrics', 'rotation_deg_per_m', 'online rot')]
PRIMARY = {'aligned', 'raw', 'trans%', 'rot'}


def runs(root, names):
    out = []
    for name in names:
        path = Path(root) / name / 'evaluation.json'
        if path.exists():
            e = json.loads(path.read_text())
            out.append({label: e[g][k] for g, k, label in METRICS} | {'lost': e['lost_frames']})
    return out


def gate(control, candidate):
    rows, regress, improve = {}, [], []
    for _, _, name in METRICS:
        a = np.array([r[name] for r in control], float)
        b = np.array([r[name] for r in candidate], float)
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        change = (b.mean() - a.mean()) / abs(a.mean()) * 100
        t = (b.mean() - a.mean()) / se if se > 0 else 0.
        verdict = ('improves' if change < -2 and t <= -2 else
                   'regresses' if change > 2 and t >= 2 else 'indistinguishable')
        rows[name] = {'control_mean': a.mean(), 'control_sd': a.std(ddof=1), 'candidate_mean': b.mean(),
                      'candidate_sd': b.std(ddof=1), 'change_percent': change, 't': t, 'verdict': verdict}
        (regress if verdict == 'regresses' else improve if verdict == 'improves' and name in PRIMARY else []).append(name)
    new_losses = max(r['lost'] for r in candidate) > max(r['lost'] for r in control)
    decision = ('accept' if not regress and not new_losses and improve else
                'reject' if regress or new_losses else 'indistinguishable')
    return {'n_control': len(control), 'n_candidate': len(candidate), 'metrics': rows,
            'regressions': regress, 'improvements': improve, 'new_losses': new_losses, 'decision': decision}


def main(root, control_names, candidate_names):
    control = runs(root, control_names.split(','))
    candidate = runs(root, candidate_names.split(','))
    if len(control) < 3 or len(candidate) < 3:
        raise SystemExit('Need at least three runs per arm')
    result = gate(control, candidate)
    for name, row in result['metrics'].items():
        print(f"{name:15s} {row['control_mean']:.4g}±{row['control_sd']:.2g} -> "
              f"{row['candidate_mean']:.4g}±{row['candidate_sd']:.2g}  {row['change_percent']:+6.1f}%  "
              f"t={row['t']:+.2f}  {row['verdict']}")
    print('decision:', result['decision'], {k: result[k] for k in ('n_control', 'n_candidate', 'regressions',
                                                                   'improvements', 'new_losses')})


if __name__ == '__main__':
    main(*sys.argv[1:4])
