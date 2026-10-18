"""Locate the first divergence between two saved runs and the decision margins there.

Compares per-frame tracking records, ignoring floating-point-only differences,
and reports the first discrete divergence, the first online pose difference,
and arbitration cost margins near the divergence. Read-only.
"""
import json
from pathlib import Path
import sys

import numpy as np

IGNORED = {'kinematic_consensus', 'kinematic_latch'}


def discrete(value):
    if isinstance(value, dict):
        return {k: discrete(v) for k, v in value.items() if k not in IGNORED}
    if isinstance(value, list):
        return [discrete(v) for v in value]
    if isinstance(value, float):
        return None
    return value


def margin(record):
    s = record.get('stereo_pose_arbitration') or {}
    m, i = s.get('map') or {}, s.get('independent') or {}
    if m.get('cost') is None or i.get('cost') is None:
        return None
    return {'choice': s.get('choice'), 'reason': s.get('reason'),
            'relative_cost_margin': (m['cost'] - i['cost']) / max(m['cost'], i['cost']),
            'inlier_difference': m.get('inliers', 0) - i.get('inliers', 0),
            'paired_z': (s.get('paired') or {}).get('z')}


def main(a, b):
    A = json.loads((Path(a) / 'run.json').read_text())
    B = json.loads((Path(b) / 'run.json').read_text())
    pa = np.loadtxt(Path(a) / 'online-poses.txt'); pb = np.loadtxt(Path(b) / 'online-poses.txt')
    if len(pa) != len(pb) or len(A['tracking']) != len(B['tracking']):
        raise SystemExit(f'Unequal run lengths ({len(pa)} vs {len(pb)} poses); compare equal coverage only')
    n = len(pa)
    pose_diff = np.abs(pa[:n] - pb[:n]).max(axis=1)
    first_pose = int(np.argmax(pose_diff > 0)) if (pose_diff > 0).any() else None
    first_discrete = None
    for x, y in zip(A['tracking'], B['tracking']):
        if discrete(x) != discrete(y):
            first_discrete = x['frame']
            changed = sorted(k for k in set(x) | set(y)
                             if k not in IGNORED and discrete(x.get(k)) != discrete(y.get(k)))
            break
    result = {'control': str(a), 'candidate': str(b), 'first_online_pose_difference_frame': first_pose,
              'first_discrete_tracking_divergence_frame': first_discrete,
              'changed_fields': changed if first_discrete is not None else [],
              'max_online_pose_difference_by_frame_100': [float(pose_diff[:k].max()) if k <= n else None
                                                          for k in (20, 40, 80)]}
    if first_discrete is not None:
        window = range(max(0, first_discrete - 2), min(n, first_discrete + 3))
        result['margins'] = {str(f): {'control': margin(A['tracking'][f]), 'candidate': margin(B['tracking'][f])}
                             for f in window}
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
