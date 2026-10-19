"""Evaluator-only: does adding bearing-only (epipolar) constraints from matches
without verified stereo depth reduce the per-frame yaw bias of stereo PnP?

Per consecutive pair: SIFT ratio-0.7 matches. (a) stereo PnP (EPnP RANSAC 2 px +
LM) on verified-depth source points (1 < Z < 100 m) -- the production-style
estimate; (b) joint refinement from (a): reprojection residuals of the PnP inliers
plus Sampson epipolar residuals (in pixels) of matches WITHOUT usable depth whose
Sampson error under (a) is < 2 px, Huber 1 px on both. Ground truth only scores.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates  # noqa: E402


def angles(R):
    return np.degrees(np.arctan2(R[0, 2], R[2, 2])), np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1)))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def sampson(R, t, x0, x1, K):
    """Sampson error (pixels) for camera motion: X1 = R^T (X0 - t) (target-from-source)."""
    Rc, tc = R.T, -R.T @ t
    E = skew(tc) @ Rc
    Ki = np.linalg.inv(K)
    F = Ki.T @ E @ Ki
    h0 = np.c_[x0, np.ones(len(x0))]; h1 = np.c_[x1, np.ones(len(x1))]
    Fx0 = h0 @ F.T; Ftx1 = h1 @ F
    num = np.einsum('ij,ij->i', h1, Fx0)
    den = np.sqrt(Fx0[:, 0]**2 + Fx0[:, 1]**2 + Ftx1[:, 0]**2 + Ftx1[:, 1]**2) + 1e-12
    return num / den


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequence-root', type=Path, required=True)
    parser.add_argument('--poses', type=Path, required=True)
    parser.add_argument('--frames', default='205:500:3')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv.setNumThreads(1)
    calib = {l.split(':')[0]: np.array(l.split()[1:], float).reshape(3, 4)
             for l in (args.sequence_root / 'calib.txt').read_text().splitlines() if l.strip()}
    K = calib['P0'][:, :3]; fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]; b = -calib['P1'][0, 3] / fx
    raw = np.loadtxt(args.poses).reshape(-1, 3, 4); P = np.tile(np.eye(4), (len(raw), 1, 1)); P[:, :3] = raw
    sift, bfm, config = cv.SIFT_create(1500), cv.BFMatcher(cv.NORM_L2), StereoSearchConfig(certified_texture_gate=True)
    rows = []
    start, stop, step = map(int, args.frames.split(':'))
    for i in range(start, stop, step):
        L0 = cv.imread(str(args.sequence_root / 'image_0' / f'{i-1:06d}.png'), 0)
        R0 = cv.imread(str(args.sequence_root / 'image_1' / f'{i-1:06d}.png'), 0)
        L1 = cv.imread(str(args.sequence_root / 'image_0' / f'{i:06d}.png'), 0)
        k0, d0 = sift.detectAndCompute(L0, None); k1, d1 = sift.detectAndCompute(L1, None)
        p0 = np.array([k.pt for k in k0]); p1 = np.array([k.pt for k in k1])
        pairs = np.array([(a.queryIdx, a.trainIdx) for a, c in bfm.knnMatch(d0, d1, k=2) if a.distance < .7 * c.distance])
        if len(pairs) < 30:
            continue
        q, t = pairs.T; x0, x1 = p0[q], p1[t]
        xr, _ = verify_stereo_depth_candidates(L0.astype(np.float32), R0.astype(np.float32), x0, config, (0., 96.))
        Z = np.where(np.isfinite(xr), fx * b / np.maximum(x0[:, 0] - np.nan_to_num(xr), 1e-6), np.nan)
        depth_ok = np.isfinite(Z) & (Z > 1) & (Z < 100)
        if depth_ok.sum() < 15:
            continue
        X = np.c_[(x0[:, 0] - cx) * Z / fx, (x0[:, 1] - cy) * Z / fx, Z]
        good, rv, tv, inl = cv.solvePnPRansac(X[depth_ok], x1[depth_ok], K, None, iterationsCount=500,
                                               reprojectionError=2.0, confidence=.999, flags=cv.SOLVEPNP_EPNP)
        if not good or inl is None or len(inl) < 12:
            continue
        ids = inl.ravel(); Xi, ui = X[depth_ok][ids], x1[depth_ok][ids]
        rv, tv = cv.solvePnPRefineLM(Xi, ui, K, None, rv, tv)
        Rw = cv.Rodrigues(rv)[0].T; tw = (-Rw @ tv).ravel()   # camera motion (source->target, camera-to-world)
        gt = np.linalg.inv(P[i - 1]) @ P[i]; gy, gp = angles(gt[:3, :3])
        py_, pp = angles(Rw)
        nodepth = ~depth_ok
        s = np.abs(sampson(Rw, tw, x0[nodepth], x1[nodepth], K))
        bear0, bear1 = x0[nodepth][s < 2], x1[nodepth][s < 2]

        def residual(v):
            R = cv.Rodrigues(v[:3])[0]; tt = v[3:]
            cam = (Xi - tt) @ R  # R^T (X - t)
            proj = cam[:, :2] / cam[:, 2:] * fx + [cx, cy]
            r1 = (proj - ui).ravel()
            r2 = sampson(R, tt, bear0, bear1, K) if len(bear0) else np.empty(0)
            return np.r_[r1, r2]
        v0 = np.r_[cv.Rodrigues(Rw)[0].ravel(), tw]
        sol = least_squares(residual, v0, loss='huber', f_scale=1.0, max_nfev=50)
        jy, jp = angles(cv.Rodrigues(sol.x[:3])[0])
        rows.append({'frame': i, 'pnp': (py_ - gy, pp - gp), 'joint': (jy - gy, jp - gp),
                     'bearing_rows': int(len(bear0)), 'depth_inliers': int(len(ids))})
    report = {}
    for name in ('pnp', 'joint'):
        v = np.array([r[name] for r in rows]) * 1000
        report[name] = {'pairs': len(v), 'yaw_mean_mdeg': float(v[:, 0].mean()), 'yaw_median_mdeg': float(np.median(v[:, 0])),
                        'yaw_abs_median_mdeg': float(np.median(np.abs(v[:, 0]))), 'yaw_sum_deg_per_100': float(v[:, 0].mean() * 100 / 1000),
                        'pitch_median_mdeg': float(np.median(v[:, 1]))}
    report['median_bearing_rows'] = float(np.median([r['bearing_rows'] for r in rows]))
    report['median_depth_inliers'] = float(np.median([r['depth_inliers'] for r in rows]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'ground_truth_used_for_estimation': False, 'report': report, 'rows': rows}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
