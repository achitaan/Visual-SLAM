"""Recursive real-image replay of the kinematic-consensus check (diagnostic only).

Frame-to-frame stereo PnP on actual KITTI images: SIFT on the left image,
independently verified sparse stereo for source points, descriptor matches,
and the production ``estimate_pose`` seeded with a constant-velocity prior
built ONLY from the replay's own previous estimates. The reference trajectory
is read after estimation, for evaluation only. Not a pipeline benchmark.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mapping_geometry import estimate_pose, match_descriptors  # noqa: E402
from stereo_depth import verify_stereo_depth_candidates  # noqa: E402


def calibration(root):
    rows = {line.split(':')[0]: np.array(line.split()[1:], float).reshape(3, 4)
            for line in (root / 'calib.txt').read_text().splitlines() if line.strip()}
    K = rows['P0'][:, :3]
    return K, -rows['P1'][0, 3] / K[0, 0], (rows['P0'][0, 2] - rows['P1'][0, 2])


def features(root, frame, sift, K, baseline, offset, stereo):
    left = cv.imread(str(root / 'image_0' / f'{frame:06d}.png'), cv.IMREAD_GRAYSCALE)
    keys, desc = sift.detectAndCompute(left, None)
    pixels = np.array([k.pt for k in keys], float)
    points = np.full((len(pixels), 3), np.nan)
    if stereo:
        right = cv.imread(str(root / 'image_1' / f'{frame:06d}.png'), cv.IMREAD_GRAYSCALE)
        bf = K[0, 0] * baseline
        bounds = (max(0., offset + bf / 100.), min(96., offset + bf / .1))
        measured, _ = verify_stereo_depth_candidates(left, right, pixels, None, bounds)
        disparity = pixels[:, 0] - measured - offset
        depth = np.where(disparity > 0, bf / np.where(disparity > 0, disparity, 1), np.nan)
        ok = np.isfinite(measured) & np.isfinite(depth) & (depth > .1) & (depth < 100)
        rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T
        points[ok] = rays[ok] * depth[ok, None]
    return pixels, desc, points, left.shape[::-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequence-root', required=True, type=Path)
    parser.add_argument('--initial-poses', required=True, type=Path, help='estimator output used only for the starting velocity')
    parser.add_argument('--evaluation-poses', required=True, type=Path)
    parser.add_argument('--first', type=int, default=455)
    parser.add_argument('--last', type=int, default=510)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--latch-frames', type=int, default=0,
                        help='keep the last plausible reference velocity for up to N frames after an unresolved trigger')
    args = parser.parse_args()
    cv.setNumThreads(1)
    K, baseline, offset = calibration(args.sequence_root)
    sift = cv.SIFT_create(1500)
    start = np.loadtxt(args.initial_poses).reshape(-1, 3, 4)
    def homogeneous(row):
        pose = np.eye(4); pose[:3] = row; return pose
    initial_velocity = np.linalg.inv(homogeneous(start[args.first - 2])) @ homogeneous(start[args.first - 1])
    arms = {'plain': None, 'kinematic': .5}
    state = {arm: initial_velocity.copy() for arm in arms}
    reference = {arm: initial_velocity.copy() for arm in arms}
    latched = {arm: 0 for arm in arms}
    records = []
    previous = features(args.sequence_root, args.first - 1, sift, K, baseline, offset, True)
    for frame in range(args.first, args.last + 1):
        current = features(args.sequence_root, frame, sift, K, baseline, offset, True)
        pairs = match_descriptors(previous[1], current[1])
        available = np.isfinite(previous[2][pairs[:, 0]]).all(axis=1) if len(pairs) else np.zeros(0, bool)
        source, target = pairs[available, 0], pairs[available, 1]
        row = {'frame': frame, 'correspondences': int(len(source))}
        for arm, limit in arms.items():
            cv.setRNGSeed(args.seed + frame)
            diagnostics = {}
            bound = None if limit is None else (reference[arm], limit)
            result = estimate_pose(previous[2][source], current[0][target], K, previous[3], 15,
                                   initial_pose=state[arm], diagnostics=diagnostics,
                                   **({} if bound is None else {'kinematic_bound': bound}))
            if result is None:
                row[arm] = {'status': 'failed', 'reason': diagnostics.get('pose_rejection_reason')}
                continue  # hold the previous velocity, as a held pose would
            state[arm] = result[0]
            report = diagnostics.get('kinematic_consensus') or {}
            unresolved = report.get('triggered') and not report.get('selected')
            if unresolved and latched[arm] < args.latch_frames:
                latched[arm] += 1
            else:
                reference[arm], latched[arm] = result[0], 0
            row[arm] = {'status': 'ok', 'translation': result[0][:3, 3].tolist(),
                        'inliers': int(len(result[1])),
                        'kinematic_consensus': diagnostics.get('kinematic_consensus')}
        records.append(row)
        previous = current
    reference = np.loadtxt(args.evaluation_poses).reshape(-1, 3, 4)
    summary = {}
    for arm in arms:
        ratios = []
        for row in records:
            truth = np.linalg.norm(reference[row['frame'], :, 3] - reference[row['frame'] - 1, :, 3])
            value = row[arm]
            row[arm]['speed_ratio_eval_only'] = (float(np.linalg.norm(value['translation']) / truth)
                                                  if value['status'] == 'ok' else None)
            ratios.append(row[arm]['speed_ratio_eval_only'])
        valid = [r for r in ratios if r is not None]
        summary[arm] = {'frames': len(ratios), 'failed': ratios.count(None),
                        'collapsed_lt_0p5': sum(r < .5 for r in valid),
                        'median_ratio': float(np.median(valid)) if valid else None,
                        'path_ratio': float(sum(r for r in valid) / len(valid)) if valid else None}
    summary['kinematic_triggered'] = sum(bool((r['kinematic'].get('kinematic_consensus') or {}).get('triggered')) for r in records)
    summary['kinematic_selected'] = sum(bool((r['kinematic'].get('kinematic_consensus') or {}).get('selected')) for r in records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'summary': summary, 'records': records,
                                       'ground_truth_used_for_estimation': False}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
