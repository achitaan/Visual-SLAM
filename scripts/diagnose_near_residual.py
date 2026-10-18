"""Evaluator-only: which near points carry sequence 01's horizontal residual?

For verified-stereo near points (Z < 20 m) matched to the next frame, compute the
reprojection residual under reference motion and break it down by image region,
stereo match distinctiveness (best vs second-best NCC), and whether the residual
is explained by depth (moving along the epipolar ray) or by object motion
(residual inconsistent with any depth). Reference poses are used only here.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates  # noqa: E402


def distinctiveness(left, right, pixel, config):
    """1 - second/best NCC on the left->right search (higher = more distinctive)."""
    radius = config.patch_size // 2
    x, y = map(float, pixel)
    patch = cv.getRectSubPix(left, (config.patch_size,) * 2, (x, y))
    width = config.patch_size + config.max_disparity
    strip = cv.getRectSubPix(right, (width, config.patch_size), (x - config.max_disparity / 2, y))
    scores = cv.matchTemplate(strip, patch, cv.TM_CCOEFF_NORMED).ravel()
    best = int(np.argmax(scores))
    others = np.abs(np.arange(len(scores)) - best) > 1
    return float(scores[best]), float(scores[others].max()) if others.any() else float('nan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequence-root', type=Path, required=True)
    parser.add_argument('--poses', type=Path, required=True)
    parser.add_argument('--frames', default='205:460:6')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv.setNumThreads(1)
    calib = {l.split(':')[0]: np.array(l.split()[1:], float).reshape(3, 4)
             for l in (args.sequence_root / 'calib.txt').read_text().splitlines() if l.strip()}
    K = calib['P0'][:, :3]; fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]; b = -calib['P1'][0, 3] / fx
    raw = np.loadtxt(args.poses).reshape(-1, 3, 4); P = np.tile(np.eye(4), (len(raw), 1, 1)); P[:, :3] = raw
    start, stop, step = map(int, args.frames.split(':'))
    sift, bfm, config = cv.SIFT_create(1500), cv.BFMatcher(cv.NORM_L2), StereoSearchConfig(certified_texture_gate=True)
    rows = []
    for i in range(start, stop, step):
        L0 = cv.imread(str(args.sequence_root / 'image_0' / f'{i-1:06d}.png'), 0).astype(np.float32)
        R0 = cv.imread(str(args.sequence_root / 'image_1' / f'{i-1:06d}.png'), 0).astype(np.float32)
        L1 = cv.imread(str(args.sequence_root / 'image_0' / f'{i:06d}.png'), 0)
        k0, d0 = sift.detectAndCompute(L0.astype(np.uint8), None); k1, d1 = sift.detectAndCompute(L1, None)
        p0 = np.array([k.pt for k in k0]); p1 = np.array([k.pt for k in k1])
        xr, _ = verify_stereo_depth_candidates(L0, R0, p0, config, (0., 96.))
        rel = np.linalg.inv(P[i - 1]) @ P[i]
        for a, c in bfm.knnMatch(d0, d1, k=2):
            q, t = a.queryIdx, a.trainIdx
            if a.distance >= .7 * c.distance or not np.isfinite(xr[q]):
                continue
            d = p0[q, 0] - xr[q]; Z = fx * b / d
            if not (1 < Z < 20):
                continue
            X = np.array([(p0[q, 0] - cx) * Z / fx, (p0[q, 1] - cy) * Z / fx, Z])
            Xc = rel[:3, :3].T @ (X - rel[:3, 3])
            du = fx * Xc[0] / Xc[2] + cx - p1[t, 0]; dv = fx * Xc[1] / Xc[2] + cy - p1[t, 1]
            if np.hypot(du, dv) > 6:
                continue
            best, second = distinctiveness(L0, R0, p0[q], config)
            rows.append([i, p0[q, 0], p0[q, 1], Z, du, dv, best, second])
    rows = np.array(rows)
    report = {'rows': int(len(rows))}
    region = np.where(rows[:, 1] < cx, 'left', 'right')
    lower = rows[:, 2] > cy + 40
    for name, mask in [('left', region == 'left'), ('right', region == 'right'),
                       ('right_lower(guardrail/road)', (region == 'right') & lower),
                       ('right_upper', (region == 'right') & ~lower),
                       ('ambiguous(second>=0.9)', rows[:, 7] >= .9), ('distinct(second<0.8)', rows[:, 7] < .8)]:
        if mask.sum():
            report[name] = {'n': int(mask.sum()), 'mean_du': float(rows[mask, 4].mean()),
                            'median_du': float(np.median(rows[mask, 4])), 'mean_dv': float(rows[mask, 5].mean())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'ground_truth_used_for_estimation': False, 'report': report}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
