# Perturbation sensitivity, disparity bias and certified texture gate (2026-10-17)

Branch `codex/slam-butterfly` (from `codex/slam-dynamic-arbitration` 47f6807).
Campaign `results/slam-butterfly-20261017`; texture pairs in
`results/slam-dynamic-arbitration-20261017`. Ground truth is evaluator-only.
All options default off; full suite 565 passed, 2 optional skips.

## 1. Priority A: what amplifies a tiny difference

Diagnostic-only flag `--diagnostic-first-ba-perturbation-m` shifts the newest
keyframe of the first committed bundle correction by the given metres, once.

| Pair (1e-9 m) | First pose difference | First discrete divergence | Changed first |
|---|---|---|---|
| 04/80 control | frame 14 | frame 24 | map-tracking inlier counts, tracked landmarks |
| 04/80 paired z>2 | frame 14 | frame 21 | same |
| 01/350 control | frame 8 | frame 18 | same |
| 01/350 paired z>2 | frame 8 | frame 36 | same |

Arbitration choices at the divergence are identical in both arms with margins of
7-95%. The amplifier is hard inlier gates (2 px reprojection, RANSAC consensus)
applied to hundreds of rows per frame: some row is always arbitrarily close to a
gate, so any perturbation flips a membership within ~10 frames, which changes map
contents and every later decision. This is deterministic chaos in discrete
estimator decisions, not floating-point instability; near-tie arbitration
(hypothesis H2) is not the primary amplifier and paired arbitration does not
remove it.

Single-run sensitivity to 1e-9 m:

| | aligned | raw | trans drift | rot drift |
|---|---|---|---|---|
| 04/80 control | +5.6% | +1.3% | -15.6% | -24.5% |
| 04/80 paired | +6.5% | -12.7% | -15.1% | +120.5% |
| 01/350 control | +6.1% | -23.9% | -6.4% | -8.6% |
| 01/350 paired | -2.7% | -0.1% | -2.8% | +5.1% |

**Consequence:** single-run 2% gates on 04/80 or 01/350 are below the noise floor;
seeds 0/1/2 do not sample it (they are near-identical). Earlier single-run
accept/reject decisions (Schur, joint tracks, selectors, paired arbitration,
kinematic consensus) are not statistically established either way.
`scripts/ensemble_gate.py` declares an ensemble rule (>2% mean change AND |t|>=2).

ENSEMBLE_RESULTS_PLACEHOLDER

## 2. Sequence-01 yaw bias: constant disparity offset rejected

`scripts/diagnose_disparity_bias.py` fits a constant disparity offset delta under
reference motion (evaluator-only):

| Seq | best delta px | near-point mean du at 0 / best |
|---|---|---|
| 00 | -0.04 | -0.28 / -0.28 |
| 01 | -0.04 | -1.35 / -1.41 |
| 04 | +0.10 | -0.28 / -0.26 |
| 06 | +0.24 | -0.27 / -0.26 |

Offsets are small and inconsistent and do not remove 01's ~5x larger near-point
residual: the 01 bias is scene-specific (candidates: repeated guardrail texture
producing wrong disparities, co-moving vehicles, or reference-pose error), not a
calibration/subpixel offset.

## 3. Certified texture gate (speed, exact)

`--fast-texture-gate`: double-precision `cv.meanStdDev` decides the 2.0 texture
gate unless within 0.01 of the threshold, where the original float32 `np.std`
decides. Max observed |difference| 1.0e-5 over 6,294 patches; 0 fallbacks.
Verifier results and counters identical on 54,636 real pixels (01/04/06); 27.8%
less verifier time. Pipeline pairs (04/80 s0, 01/350 s0/s1/s2) are byte-exact in
poses, map, tracking, BA decisions and metrics. Whole-case timing is inconclusive:
identical control runs varied 239-373 s (OneDrive sync, browser and other user
processes active); pair changes -12%, -14%, -39%, +21%. Expected effect ~5%.
Decision: retain opt-in exact speedup; whole-case gain unconfirmed.
