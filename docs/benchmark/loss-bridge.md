# Stereo loss bridge and Schur + minority v3 (2026-10-18)

Branch `codex/slam-schur-v3` (dd06aa3 + v3 b217ffa + bridge 0fdc465, review fixes d5fc1d7).
All options opt-in; full suite 589 passed, 2 optional skips. Ground truth evaluator-only.
Campaign `results/slam-loss-bridge-20261018`.

## Diagnosis of the permanent loss (Schur + minority v2, -1e-9 nudge, 878 lost frames)

Frame 222: map tracking locked onto the overtaking car (2.65 m from constant
motion); a plausible static minority (58 inliers, 0.07 m) was rejected by the
downstream 25% ratio gate in stereo-map refinement; the stereo reference supplied
the pose and dropped map associations. Frame 223: no flow tracks, 32 descriptor
matches, map PnP failed; the 222->223 stereo reference picked the car consensus
and failed reverse verification. Afterwards no path re-anchored: frame-to-frame
stereo is limited to <=3 frames from the last accepted stereo frame, relocalization
only uses stale keyframes, and lost frames publish a held (zero-motion) pose.

## Fix

* v3 carries the minority ratio waiver through `refine_stereo_map_pose` and the
  reverse `_refine_supported_pose_seed`/`estimate_pose` (only for a selected
  kinematically plausible minority; count/coverage/reprojection/cheirality/bound kept).
* `--stereo-loss-bridge`: only after all existing paths fail, dead-reckon the lost
  frame from the last accepted frame with the last verified increment and retry a
  reverse-verified, physically deduplicated stereo PnP from the most recent frame
  (accepted or bridged) with the minority kinematic bound (0.5 m + 1 g per frame);
  success relocalizes through the stereo-reference keyframe path; bounded to 30
  frames; source pose reloaded every attempt (map-correction safe).

## Full KITTI 01

| Run | lost | aligned | raw | trans % | rot deg/m | wall s |
|---|---|---|---|---|---|---|
| control (3 nudges) | 1/1/1 | 72.0/70.2/66.3 | 292.8/263.5/242.1 | 7.81/7.77/7.60 | .0124/.0122/.0117 | 1315-1359 |
| Schur+v2 -1e-9 | 878 | 654.4 | 1081.8 | 80.41 | .0769 | 695 |
| Schur+v3+bridge -1e-9 | 0 | 50.93 | 271.08 | 5.605 | .01158 | 899 |
| Schur+v3+bridge | 0 | 49.72 | 267.25 | 5.589 | .01158 | 894 |
| control+bridge | 0 | 64.52 | 272.55 | 7.448 | .01168 | 1061 |

Pending: third nudged replicate of each candidate; Schur on full 06 (3 v 3; 2 v 2
so far shows Schur somewhat worse but within a large 06 noise floor). The bridge
is inert on sequences without losses (04/06 had 0 lost frames).

## Final decisions (2026-10-18)

Decision rule: `scripts/ensemble_gate.py` (3 perturbation runs per arm; >2% mean
change and |t|>=2; accept only if no metric regresses, no new losses, >=1 primary
improves) on full KITTI 01, plus no change/regression on full 04 and 06.

| Candidate | Full01 (3 v 3 vs control) | Full04 / Full06 | Decision |
|---|---|---|---|
| **minority v3 + loss bridge (original LSMR solver)** `--stereo-kinematic-consensus --stereo-kinematic-policy persistent_prior_minority --stereo-loss-bridge` | aligned 69.48 -> **48.59 m (-30.1%, t=-10.9)**; trans 7.73 -> **5.54% (-28.3%, t=-20.3)**; rot -4.5% (t=-1.8, n.s.); raw +4.3% (n.s.); lost 1 -> **0** | **byte-identical** poses, online poses, map, keyframes and BA decisions on both (car-lock never triggers; no losses) | **Accept as opt-in** (not default) |
| loss bridge only `--stereo-loss-bridge` | aligned **-8.6%** (t=-2.93), trans -4.2% (t=-4.8), rot -3.5% (t=-2.0), raw n.s., lost 1 -> 0 | covered by the byte-identical m3b runs (bridge enabled, never invoked) | **Accept as opt-in** |
| Schur + v3 + bridge | aligned -28.7%, trans -27.7%, rot -3.9% | full06 Schur: aligned +34.5% (t=2.95), rot +12.8% (t=2.21) | Reject (Schur) |
| Schur + minority v2 | 1 of 3 runs lost 878 frames | — | Reject |

Review: two independent reviews of the bridge, one final review of v3 + bridge;
all major findings fixed except one deliberate design choice, now documented and
pinned by a test: the bridge's own recovery measurement always uses the minority
waiver, independent of `stereo_kinematic_policy` (the accepted bridge-only
ensemble was measured this way). Full suite: 590 passed, 2 optional skips.

Remaining gap to the historical native C++ reference on 01 (~14.9 m aligned,
1.87% drift): 48.6 m / 5.54%. Remaining frames 463-491 car-lock frames and the
sequence-01 heading (forward-motion yaw/lateral ambiguity) are the largest
residual mechanisms. Deferred: Schur with a bounded total correction
(shifted-RHS formulation; snapshot diagnostic first), controlled timing campaign
on a quiet machine.
