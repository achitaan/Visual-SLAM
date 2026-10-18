"""Evaluator-only diagnosis of a constant stereo disparity bias (yaw-bias hypothesis).

For consecutive frames, verified stereo gives source depth Z = fx*b/(d+delta).
Reprojecting with the reference motion predicts target pixels; the delta that
minimises robust reprojection error is estimated per sequence. A consistent
nonzero delta across sequences indicates a sensor/verifier bias; a delta that
differs by sequence points to scene-dependent errors instead. Ground truth is
used ONLY here, never by the estimator.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates  # noqa: E402


def rows(root, poses, frames, sift, matcher):
    calib = {l.split(':')[0]: np.array(l.split()[1:], float).reshape(3, 4)
             for l in (root / 'calib.txt').read_text().splitlines() if l.strip()}
    K = calib['P0'][:, :3]; fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    baseline = -calib['P1'][0, 3] / fx
    out = []
    config = StereoSearchConfig(certified_texture_gate=True)
    for i in frames:
        L0 = cv.imread(str(root / 'image_0' / f'{i-1:06d}.png'), 0)
        R0 = cv.imread(str(root / 'image_1' / f'{i-1:06d}.png'), 0)
        L1 = cv.imread(str(root / 'image_0' / f'{i:06d}.png'), 0)
        k0, d0 = sift.detectAndCompute(L0, None); k1, d1 = sift.detectAndCompute(L1, None)
        p0 = np.array([k.pt for k in k0]); p1 = np.array([k.pt for k in k1])
        xr, _ = verify_stereo_depth_candidates(L0.astype(np.float32), R0.astype(np.float32), p0, config, (0., 96.))
        ok = np.isfinite(xr)
        pairs = [(a.queryIdx, a.trainIdx) for a, b in matcher.knnMatch(d0, d1, k=2)
                 if a.distance < .7 * b.distance and ok[a.queryIdx]]
        if not pairs:
            continue
        q, t = map(np.array, zip(*pairs))
        rel = np.linalg.inv(poses[i - 1]) @ poses[i]
        for qq, tt in zip(q, t):
            out.append((i, p0[qq, 0], p0[qq, 1], p0[qq, 0] - xr[qq], p1[tt, 0], p1[tt, 1], *rel[:3, :4].ravel()))
    return np.array(out, float).reshape(-1, 18), fx, cx, cy, baseline


def residuals(data, delta, fx, cx, cy, baseline):
    u, v, d, tu, tv = data[:, 1], data[:, 2], data[:, 3] + delta, data[:, 4], data[:, 5]
    rel = data[:, 6:].reshape(-1, 3, 4)
    valid = d > .5
    Z = fx * baseline / np.where(valid, d, 1)
    X = np.c_[(u - cx) * Z / fx, (v - cy) * Z / fx, Z]
    Xc = np.einsum('nji,nj->ni', rel[:, :, :3], X - rel[:, :, 3])  # R^T (X - t)
    pu = fx * Xc[:, 0] / Xc[:, 2] + cx; pv = fx * Xc[:, 1] / Xc[:, 2] + cy
    r = np.hypot(pu - tu, pv - tv)
    return np.where(valid & (Xc[:, 2] > 1), r, np.inf), pu - tu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--poses-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv.setNumThreads(1)
    sift, matcher = cv.SIFT_create(1500), cv.BFMatcher(cv.NORM_L2)
    plan = {'01': range(205, 460, 6), '04': range(5, 270, 6), '06': range(105, 1000, 20), '00': range(5, 4500, 100)}
    report = {}
    for seq, frames in plan.items():
        root = args.data_root / 'sequences' / seq
        gt = args.poses_root / f'{seq}.txt'
        if not root.exists() or not gt.exists():
            continue
        raw = np.loadtxt(gt).reshape(-1, 3, 4)
        poses = np.tile(np.eye(4), (len(raw), 1, 1)); poses[:, :3] = raw
        data, fx, cx, cy, b = rows(root, poses, list(frames), sift, matcher)
        inlier = residuals(data, 0., fx, cx, cy, b)[0] < 3
        data = data[inlier]
        if len(data) < 50:
            report[seq] = {'rows': int(len(data)), 'best_delta_px': None, 'reason': 'insufficient_data'}
            print(seq, report[seq], flush=True)
            continue
        grid = np.round(np.arange(-1., 1.0001, .02), 3)
        cost = [float(np.mean(np.minimum(residuals(data, g, fx, cx, cy, b)[0], 3.) ** 2)) for g in grid]
        best = float(grid[int(np.argmin(cost))])
        near = data[:, 3] > fx * b / 20
        _, du0 = residuals(data, 0., fx, cx, cy, b)
        _, du1 = residuals(data, best, fx, cx, cy, b)
        report[seq] = {'rows': int(len(data)), 'best_delta_px': best,
                       'cost_at_0': cost[int(np.argmin(np.abs(grid)))], 'cost_at_best': min(cost),
                       'near_right_fraction': float(np.mean(data[near, 1] > cx)) if near.any() else None,
                       'mean_du_near_at_0': float(np.mean(du0[near])) if near.any() else None,
                       'mean_du_near_at_best': float(np.mean(du1[near])) if near.any() else None}
        print(seq, report[seq], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'ground_truth_used_for_estimation': False,
                                       'purpose': 'evaluator-only diagnosis', 'sequences': report}, indent=1))


if __name__ == '__main__':
    main()
