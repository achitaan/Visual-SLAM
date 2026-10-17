# Dynamic-object kinematic consensus and paired arbitration (2026-10-17)

Branch `codex/slam-dynamic-arbitration` (from `694faba`). All changes are opt-in;
defaults are unchanged (full suite 552 passed, 2 optional skips). Ground truth is
evaluator-only. Campaign: `results/slam-dynamic-arbitration-20261017` (runs.json,
protocol.json, logs). Gates unchanged: no new losses; <=2% regression per
final/online aligned/raw ATE and translation/rotation drift.

## Diagnosis that motivated the experiments

* Full01 (frozen mapper, `slam-next-20261016/fast-01-1101-s0`): 77.3 m of the 80.7 m
  total path deficit occurs in frames 460-510, where an overtaking car moves with the
  camera; speed ratio 0.03-0.17 for 29 frames while tracking is reported. A prior-free
  PnP on the same SIFT/verified-stereo rows finds both a static ~2.57 m/frame model
  and a co-moving ~0.2-0.35 m/frame model. Evaluator-only counterfactual: correct
  motion in 463-508 gives 48.8 m aligned ATE.
* A persistent yaw bias (-16 mdeg/frame median, corr. -0.77 with lateral error) is
  present with BA off and in raw VO, so it originates in the frontend/measurements.
* Schur-vs-LSMR 04/80 divergence: first discrete change at frame 31, amplified at
  frame 32 by an arbitration decided on a 0.27% cost margin, followed by association
  dropping; 242/277 applied full01 BAs stop at `max_nfev=30`.

## Candidates and results

| Candidate | Case | Result | Decision |
|---|---|---|---|
| Kinematic consensus (alternative, 5-frame latch) | 04/80 s0 | never triggered; poses/map/tracking exact | inert |
| | 01/350 s0 | aligned +2.9%, raw +2.5%, rotation drift +11.9%, wall +30% | **fails gate** |
| | full01 s0 vs new control | aligned -3.5%, raw +1.9%, rotation drift +3.0/+3.2% (final/online), lost 1->1; 460-510 path deficit 77.4->74.8 m | **fails gate**; lock not broken |
| Paired z>2 arbitration | 04/80 s0/1/2 | aligned +13.1% (online +38.5%), drift -15%, rotation -35% | **fails gate** |
| | 01/350 s0/1/2 | aligned +8.3%, raw -14.1%, drift -2.9%, rotation -8.8% | **fails gate** |
| Persistent policy (1 g latch + reject implausible map pose) | 01/520 s0 | rejection at frame 223 led to permanent loss (297 lost frames) | **rejected** |

The new full01 control reproduces the archived 71.972 m aligned ATE exactly.
Seeds 0/1/2 produced near-identical prefixes, so they are not independent replicates.

## Mechanism findings

* The alternative consensus breaks the lock only when the frame-to-frame stereo
  reference supplies the pose (frames 463, 464, 467: speed ratio 1.02 vs 0.12). When
  map tracking supplies it, the static subset among map landmarks rarely forms a
  valid consensus (`insufficient_inlier_support`), and flow/visibility are seeded by
  the locked prediction.
* A fixed latch expiry lets the locked motion become the reference (from frame 474).
* Rejecting implausible map poses without a recovery path is catastrophic: after 3
  failed frames the frame-to-frame stereo geometry is unavailable and tracking does
  not recover.
* Paired arbitration and the earlier joint/Schur candidates show the same pattern:
  lower drift/raw ATE with higher aligned ATE. Error cancellation with the yaw bias is
  a plausible contributor and needs a separate diagnosis.

## Next steps (not run)

1. Seed flow/visibility and the map-tracking prior from the latched plausible velocity
   instead of the locked estimate, and prefer the prior-free stereo reference when the
   map pose is implausible, without rejecting to loss.
2. Diagnose the sequence-01 yaw bias from image evidence before further arbitration work.

## Reproduction

`.cache/slam-dynamic-arbitration-run.py ARM:SEQ:FRAMES:SEED` (arms `control`,
`kinematic`, `paired`, `persistent`); offline replay:
`scripts/replay_kinematic_consensus.py --latch-frames 5` (diagnostic, not a benchmark).
