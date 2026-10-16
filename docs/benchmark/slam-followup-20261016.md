# Follow-up implementation: accuracy, solver speed, matching and publication

The further implementation has **not established a larger acceptable end-to-end
speedup or an accuracy improvement**. The earlier exact singleton shortcut
remains the retained measured gain (about 6% on the paired prefixes). Several
larger apparent gains fail trajectory gates. The implementation branches below
are reviewable, tested experiments, not production promotions.

This work retains our tracking, map, recovery and optimization logic. ORB is
OpenCV feature extraction only. XFeat supplies image features only; it does not
provide poses, learned depth or another SLAM engine. Defaults, the frozen ROOT
checkout, datasets, baseline environments and old results remain unchanged.
No branch has been pushed or merged.
ROOT remains `6e7e384d36491242c12727624ee7cfc68f3b70c3`; its tracked `src/`
still has no diff against inspected revision `91a8a2555d9639fc96bcc6f5b75df98ad4f3d1dd`.

## Evidence and conditions

The actual machine is Windows, i5-11400F, 16 GiB RAM and GTX 1660 SUPER 6 GiB,
driver 581.95. The isolated existing GPU interpreter is Python 3.12.14,
NumPy 2.5.3, SciPy 1.18.1, OpenCV 5.0.0 and Torch 2.7.1+cu126. OpenCV and
OMP/MKL/OpenBLAS threads are capped at one. Heavy runs are serial. No new
baseline dependencies or environment settings were installed.

Each fresh pair uses SIFT1500 unless its explicit feature arm says otherwise,
calibrated stereo, loops off, precise LSMR, recent/bounded-fixed BA, and the
previously retained fast-supported-rows option. Commands, source hashes, seeds,
coverage, memory, stage statistics, online/final metrics and latency are retained
in [the evidence directory](slam-followup-evidence/cases.csv).
The [JSON comparison](slam-followup-evidence/comparisons.json) applies the
predeclared gates; [incomplete attempts](slam-followup-evidence/incomplete-attempts.json)
are preserved separately. All complete cases include every original frame,
including held/lost frames. SE(3) alignment fits no stereo scale. Ground truth
is used only after shutdown for evaluation. Consecutive-frame RPE is recomputed
from the saved complete trajectories. The existing evaluator-only
[full01 diagnosis](slam-next-evidence/full01-drift.json) shows drift growing
through frames300–899 and a loss at507/recovery508. These new350-frame screens
do not validate that later interval; failed screens do not advance to full runs.

Accuracy nonregression requires no new losses and at most 2% regression in
each final/online aligned ATE, raw ATE, translation drift and rotation drift,
with an absolute floor of 1e-6 in the metric's unit. The primary accuracy target
was at least 5% lower 01 translation drift. A target improvement cannot cancel
another gate failure. Original 04 seed0/1/2 metrics are identical; 01 baseline
relative standard deviations are below .024% for these metrics. The observed
algorithm regressions are substantially larger than that existing repeat spread.

Whole-case comparisons use the fresh control within each campaign. Later
feature, grouped-matching and publication pairs both use `--no-export-images`:
the dataset PNGs remain available, while complete map/observation/pose exports
are retained and timed. Do not compare those times causally against the earlier
image-export convention. Cached matcher timings are not whole-pipeline gains.
Historical native full01 remains a separate implementation/environment reference,
not a language-only or CuPy speed comparison. No new raw-VO/offline-graph sweep
was made in this follow-up; those older outputs remain separately labeled.

## Implemented candidates and decisions

| Change / source branch | Verification | Paired development finding | Decision |
|---|---|---|---|
| Damped point-block Schur step, `codex/slam-solver` | 502 passed, 2 optional skips; independent augmented systems and genuine high-precision frozen-state oracle | Whole-case -13.4% on 04, -15.9% on 01; 01 drift -9.69%, but 04 aligned ATE +24.82% | Reject promotion; preserve precise LSMR fallback and original gates |
| Expose existing disjoint reserved-stereo guard, `codex/slam-accuracy` | 505 passed, 2 skips; ownership, aliases, fitting rows, stale geometry and actual disjointness | All ten 04 proposals rejected; aligned ATE +211% | Reject policy; do not relax thresholds to obtain a pass |
| Bound existing joint-tracks residuals and linearize boundary graph preparation, `codex/slam-accuracy` | 513 passed, 2 skips; manufactured pose/XYZ, gauges and total-row cap | 01 drift -9.48%, raw ATE -33.74%, aligned ATE +4.70%; 04 aligned ATE +5.98%; runtime increases | Keep bounded experimental alternative; no accuracy promotion |
| Joint tracks + unchanged Schur backend, `codex/slam-joint-schur` | 529 passed, 2 skips | 04 time -15.17% vs joint LSMR, but aligned ATE +97.06% vs original mapper | Reject combination; interrupted 01 control at100 is not a350-frame result |
| Exact per-frame sparse-stereo query reuse, `codex/slam-stereo-reuse` | 499 passed, 2 skips; threshold/tie/config/border/mutation/cap invalidation | Exact final/online poses, maps and decisions; 04 time -2.07%, 01 +3.78% | Not retained as a speed improvement |
| Shared bounded CUDA distance tiles, `codex/slam-match-reuse` | 509 passed, 2 skips; multiple tiles, ambiguity/cancellation/metric/fallback cases | Actual mapper operands improve matcher stage only about1–4%; same CPU correspondences | No whole-case advancement under declared20% stage-admission gate |
| Certified ratio rejections, `codex/slam-matching-rejections` | 516 passed, 2 skips; 7 targeted rerun after explicit rejected-row guard | Actual matcher stage about17–19% faster, exact CPU pairs; still below20% on all three operands | Keep opt-in experiment; no pipeline gain claimed |
| ORB feature/descriptor/retrieval contracts, `codex/slam-features` | 494 passed, 2 skips; manufactured metric motion and binary metric guards | 04 ATE .078897→.291008; 01 has107 lost frames and is14.1% slower | Reject this fixed configuration; no feature-count/ratio rescue |
| Pinned XFeat sparse features, `codex/slam-xfeat` | 499 passed, 2 skips; real checkpoint CPU/CUDA deterministic inference and export provenance | 04 ATE .078897→.150600; 01 has95 lost frames despite~17% less runtime | Reject this configuration; tracking failure is not a throughput win |
| Physical landmark/pixel group ratio matching, `codex/slam-grouped-matching` | 496 passed, 2 skips; 12 targeted after one-pass group indexing | 04 drift -21.74%, but ATE +45.14% and rotation drift +34.78%; 01 drift -3.02%, rotation drift +12.04%; slower | Reject accuracy promotion |
| Immutable current-frame publication before local BA, `codex/slam-pose-publication` | 495 passed, 2 skips; actual hook ordering, initialization/lost coverage, errors, outside-lock callback and JSONL CLI | See publication result below | Experimental; online accuracy remains a separate gate |
| Weak-direction reduced-geometry landmark selection, `codex/slam-information` | 505 full tests passed,2 skips;20 focused final cases | Equal200-point/scalar-row budgets on04; translation drift -10.97%, but final ATE +29.48% and rotation drift +47.37%; time +.57% | Reject unchanged selector; no01/seed/full advancement |

Implementation commits and top-level runtime file hashes are in
[source-branches.json](slam-followup-evidence/source-branches.json).
The XFeat attribution manifest and per-case recursive source archives also
retain its vendored network/extractor hashes.
The paired [accuracy/runtime plot](slam-followup-evidence/accuracy-runtime.svg)
shows why lower runtime alone does not establish a better estimator.
Its Joint+Schur ATE comparison is against joint LSMR (+85.94% on04); the
table additionally gives its regression against the original mapper (+97.06%).

The subsequent [landmark-selection report](../../../slam-information/docs/benchmark/landmark-information-selection.md)
derives its dimensionless IRLS geometry proxy and exact boundary/fixed-row
budget. It preserves the recent cameras and connecting tracks, changes10–17
of200 landmarks in seven actual BA calls, and applies all9 proposals. It adds
1.289s selection work; p99 latency rises10.13%, investigated in its saved frame
samples. This is implemented and tested, but has no accepted accuracy/speed
gain. Its score is not calibrated covariance or robust local curvature.

## What the new code does

The Schur backend includes declared damping in camera and point blocks, uses
small point solves rather than inverses, back-substitutes, and checks normal
gradient residuals. It retains double precision and the original SciPy outer
TRF/objective/chart/masks/gauge/acceptance path. Source-verified per-solve hooks
do not patch installed SciPy or module globals. Unsupported/unsafe systems use
precise LSMR. Correct linear solves can still change nonlinear iterations and
later discrete frontend decisions: a small first04 BA difference later changes
tracked landmarks. This is why the trajectory gate stays binding.
[Detailed solver evidence](../../../slam-solver/docs/benchmark/schur-solver-experiment.md).

Joint tracks reuses the existing image-space model: formerly fixed-world
landmarks become variables with their existing observations. It adds no depth
penalty or arbitrary covariance. The total scalar-row cap includes boundary
observations. A star replaces observer cliques without changing connected
components or anchors. The separate guard verifies actual physical-observation
reservation; old variables named `held_out` remain fitting rows, not validation.
[Joint/guard evidence](../../../slam-accuracy/docs/benchmark/joint-landmark-and-reserved-guard.md).

Sparse-stereo reuse caches only identical queries, configurations and calibrated
search bounds in one owned immutable image pair. The original CPU verifier
still makes every decision, including reverse checks and near ties; at capacity
it runs uncached. Hits were3815/20264 queries on04 and33832/218624 on01. Avoiding
some repeated work did not produce a consistent whole-case improvement.

CUDA tiles upload each descriptor operand once, share bounded distance tiles
between directions, and download four compact top-two outputs. Certified
rejection uses the unchanged squared-distance error envelope delta: for0<r<1,
`s0-r*r*s1 > 2*delta` proves a ratio rejection even if the nearest identity
changes. It only skips already-rejected GPU rows; accepted correspondences
and uncertain/cancellation cases retain the CPU checks. On actual frames20/40/70,
original matcher medians were5.911/7.625/6.903ms; certified rejection gave
4.887/6.164/5.659ms. Eight counterbalanced warm repetitions per case include
transfers, CPU checks and synchronization. The first call in a warm CUDA context
is separately recorded; it is not a library-cold result. Shared Torch pool
memory is not isolated per-arm or CuPy pool memory. The capture trajectory/map
is byte-exact and every arm's correspondences match the CPU oracle.
[Probe data](slam-followup-evidence/matching-probe/probe.json).

Group matching addresses a different issue: two appearance rows of the same
landmark should not be the two competing physical hypotheses. It computes exact
minimum distances between physical groups, with a strict mutual ratio and bounded
CPU masks. A manufactured24-point scene recovers known metric motion where the
old row ratio produces zero matches. Actual frozen mapper operands show same-LM
nearest-two competition, but do not prove those matches are correct. The real
trajectory screen fails despite this locally sensible construction. Original
row matches still supply reservation exclusions and physical aliases remain
single owned observations. No confidence weights, pose priors or ratio tuning
were introduced to rescue the result.

## Feature dependency and leakage review

ORB uses32-byte uint8 descriptors and Hamming, with explicit binary retrieval
sketches and separate family/cache contracts. SIFT128 float/L2 stays the default.
Indexed SIFT-only retrieval is rejected for other families; loops stay off.

XFeat is attributed to
[verlab/accelerated_features](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a),
commit `e92685f57f8318b18725c5c8c0bd28c7fe188d9a`. Two upstream sparse-network
files are byte-identical; four sparse extraction methods are adapted with
explicit initialization. Apache2 license/NOTICE/source manifest are retained.
There is no upstream learned matcher, training code, automatic downloader or
Torch Hub execution. Existing Torch/OpenCV/NumPy suffice; no poselib/kornia/gdown
dependencies were added. The explicit checkpoint is loaded with `weights_only=True`
only after SHA256 verification:
`0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b`.
The adapter retains upstream sparse inference, float32 image-feature inference,
64-D L2 descriptors and current-frame inputs. BA remains double precision.
CPU/CUDA choices, checkpoint and vendored source hashes are exported.

No local training, trajectory fitting or feature-threshold search was performed.
Upstream states MegaDepth and COCO20k training; pretraining image overlap has not
been exhaustively audited.01/04 are development data.06 remains unused by these
feature candidates, although historical baseline results already exist.
The [ML audit](slam-followup-evidence/slam-xfeat/ml-audit.json) records provenance,
coverage and baseline feature/depth/inlier distributions. These negative results
apply to the fixed integration, not every possible use of the XFeat paper.

## Publication and remaining work

| Serial-read publication | 04/80 control → early | 01/350 control → early |
|---|---:|---:|
| p50 ms | 433.61 → 403.94 | 574.22 → 561.32 |
| p95 ms | 2283.87 → 810.62 | 2275.70 → 977.12 |
| p99 ms | 2524.43 → 861.38 | 2454.49 → 1061.51 |
| Whole-case s | 56.328 → 52.125 | 320.437 → 317.672 |
| Online aligned ATE m | .076953 → .078794 | 7.240054 → 7.240125 |
| Online raw ATE m | .319809 → .326575 | 23.140514 → 23.140271 |

The observed p95 reductions are64.5% and57.1%. All final poses, process-return
poses, sparse maps, tracking records and BA acceptance decisions are exact in
both pairs, and the new default controls reproduce the pre-publication mapper's
poses/maps exactly. [Byte-level checks](slam-followup-evidence/exact-refactors.json).
The 01 online screen passes every gate; 04 online aligned/raw ATE regress
2.393%/2.116%, so the candidate is **not promoted**. No unchanged seed/full sweep
is justified. The single-pair whole-case changes are not retained throughput
gains. [Latency plot](slam-followup-evidence/publication-latency.svg).

The benchmark source is `b0dc287`; subsequent `a87a290` only guarantees mapper
shutdown even if stream close fails. The495-test full suite passed before the
cases;9 focused tests passed after that resource-cleanup change, including an
actual application stream-close failure. All timed sources stayed unchanged.

`PublishedPose` owns an immutable tuple copy, frame/status/phase and map/geometry
revisions. The callback executes after releasing the map lock. Every successful
process call publishes exactly once; initialization/held early returns publish
at process return. Consumer exceptions propagate instead of silently losing a
frame. `--pose-stream NEW.jsonl --pose-publication before_bundle` in the main
application writes and flushes each packet to an exclusively created file.
The evaluator measures receipt by an in-memory consumer; JSONL I/O is tested
functionally but not included in that callback timing. Capture-lock duration
is included in publication latency, not separately profiled. There is no new
mapping queue; inherited worker statistics remain in BA reports when enabled.

This is publication before local BA, after keyframe construction. Tracking still
waits for synchronous BA before reading the next frame. Internal poses/predictions,
geometry caches and correction validation retain their original behavior.
Whole-case clocks include all mapping and shutdown; there is no hidden queue,
discarded solve, deferred mapping or throughput claim. A real sensor queue and
concurrent tracking remain unimplemented. [PTAM](https://www.robots.ox.ac.uk/~lav/Papers/klein_murray_ismar2007/)
motivates separation, but does not prove this serial prototype is streaming.

The existing CuPy shadow-NCC result remains negative:128-query CPU scoring was
2.65ms versus roughly15–17ms Torch and19–26ms CuPy, with zero accelerated
acceptance decisions. It is not adopted. CuPy does not move the current SciPy
nonlinear solver or OpenCV pipeline onto the GPU. The installed SciPy robust
Jacobian scaling and actual residual callback counts remain the reference;
`nfev` excludes numerical-Jacobian calls.
[SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html),
[CuPy performance guidance](https://docs.cupy.dev/en/stable/user_guide/performance.html).

Full calibrated raw/whitened/robust reduced-pose conditioning, correlated
image/map covariance, validated information-based local-problem selection,
QR/nullspace elimination, consistent incremental marginalization, true concurrent
tracking/mapping and GPU-resident BA remain deferred. No uncalibrated depth
weights, robust-loss removal, arbitrary pose prior, fitted stereo scale or
external SLAM engine was added. A previously rejected `verified_all` full04
experiment was found before replay: ATE+14.6%, drift+19.3%; it was not rerun.
The prior within-frame extraction overlap confirmation also prevents recycling
the same scheduling experiment as a new proposal.

Further promotion needs fresh independent review. Lane's eight-call delegation
budget is exhausted with token counters unknown; a request for two additional
review calls is pending. No unreviewed experiment changes production defaults.
The cumulative serial-run ledger is14298.872 seconds (3h58m18.872s), including
the retained partial/failed attempts, leaving101.128 seconds in the authorized
four hours. There are34 completed follow-up cases and2 incomplete attempts.
Additional expensive runs require a new explicit resource budget. A request for
two further hours is pending; silence does not authorize more runs.

## Reproduction and retained artifacts

Use the runtime `source_commit` in the relevant protocol in an isolated checkout
and the exact interpreter/argument array in its evidence `runs.json`; choose a
**new output directory**. Preserve
the existing output and checkpoint. Use the same local dataset and evaluator
GT roots, seed, OpenCV/BLAS thread caps and export convention. The optional
XFeat checkpoint URL is the pinned upstream `weights/xfeat.pt` at the cited
commit; verify the hash above before passing `--xfeat-weights PATH`.

Run correctness from that worktree with the existing GPU interpreter:
`python -B -m pytest tests -q --basetemp=NEW_TEMP_DIRECTORY`.
Do not run heavy correctness checks concurrently with a timed case. New flags
are opt-in; do not combine failed candidates and call that a validated mapper.
Publication additionally exports `process-return-poses.txt`, so unchanged internal
online outputs can be distinguished from earlier immutable published poses.

The original result directories retain source snapshots, evaluator hashes,
commands, complete poses/maps, diagnostics, deadlines and logs. This compact
evidence copies evaluations, BA reports, paired CSV/JSON and plots; its
[artifact manifest](slam-followup-evidence/artifact-manifest.json) identifies
the retained large originals by path/size/SHA256 instead of duplicating them.
The posthoc consolidation script is retained as
`slam-followup-evidence/consolidate.py.txt`; copy it to
`ROOT/.cache/build-slam-followup-evidence.py` and run it with the same interpreter
to regenerate the CSV/JSON/Matplotlib figures from retained originals/worktrees.
Lossless NTFS compression preserved checked content hashes and mtimes; no old
result was deleted or moved. Storage interruptions remain explicit limitations,
never simulated benchmark results.
