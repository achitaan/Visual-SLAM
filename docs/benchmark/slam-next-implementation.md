# Custom Python SLAM implementation campaign

Campaign: 2026-10-16. Implementation branch: `codex/slam-next`. Base:
`6e7e384d36491242c12727624ee7cfc68f3b70c3`; tracked source at admission matched
`91a8a2555d9639fc96bcc6f5b75df98ad4f3d1dd`. The original checkout, dirty dashboard
files, datasets, historical outputs and baseline environments are preserved.
All new estimator controls default to the historical behavior. Nothing was
pushed, merged, or substituted with an external SLAM engine.

Retain `--fast-supported-rows`: six prefix pairs show median whole-case gains
of 6.51% (04/80) and 6.31% (01/350), with exact outputs. Full01 and full04
also preserve the verified control outputs. No accuracy gain has been
demonstrated. Analytic derivatives, connected selection and the BA worker are
opt-in experiments; the tested CuPy NCC path is rejected for pipeline adoption.
The fresh full06 holdout pair is also exact and reduces whole-case time 5.70%.

## Implemented changes and their contracts

| Control | Implementation | Decision scope |
|---|---|---|
| `--bundle-jacobian analytic` | Sparse raw derivatives in additive Rodrigues/world XYZ; same masks, clipping, right projection, objective and solver. Branch-boundary numerical fallback. | Experimental; derivative correctness does not establish trajectory equivalence. |
| `--bundle-selection connected` | Connected camera expansion through existing observation/index records, bounded traversal and total scalar residual rows. Same anchors and physical observation ownership. | Experimental accuracy candidate. |
| `--bundle-selection recent_budgeted` | Recent cameras subject to the same candidate/observation/row limits. | Matched selection control. |
| `--bundle-execution snapshot` | Immutable read set, detached synchronous solve and validated owner-thread commit. | Deterministic concurrency reference. |
| `--bundle-execution background` | One private solver job, bounded snapshot, owner commit, explicit rejection/recompute and shutdown drain. | Conservative handoff prototype, not concurrent tracking. |
| `--compact-ownership` | Store the first claimant ID per physical pixel; collect both IDs on conflict. Avoid singleton set allocation for every observation. | Exact outputs, but no measured timing benefit in the first two pairs; not promoted. |
| `--fast-supported-rows` | A finite singleton measurement is exactly close to itself; avoid two redundant `allclose` calls, retaining the original path for aliases. | Retain as an opt-in speed improvement; independent control and alias tolerances unchanged. |
| `benchmark_sparse_stereo.py` | Bounded CPU/Torch/CuPy forward NCC comparison on identical CPU-interpolated image patches. | Component experiment only; CPU verifier remains authoritative. |

No uncertainty prior, robust-loss change, solver-tolerance relaxation, SE(3)
chart change, learned feature dependency or GPU BA solver was introduced.

Snapshot admission bounds the copied geometry; it does not copy unused image
or descriptor buffers. The read set includes calibration, geometry,
observations, revisions and pose history. Appended non-keyframe poses are
allowed only after validating the unchanged prefix and newly appended motion
constraints. Geometry changes conflict. Correction commit remains atomic under
the existing map lock. No queue of delayed solves accumulates: the application
drains the previous solve before the next tracking call and before conflicting
pruning. This can overlap input loading/publication but cannot hide BA behind
tracking. Immutable published poses and corrected final poses are evaluated
separately. A discarded worker solve triggers a synchronous recomputation;
cancellation joins and discards private work.

In the 04/80 seed0 background case, all nine solves were accepted, none were
discarded, and final poses/map matched the control exactly. Published poses
differ, as expected from deferring correction until the next boundary.
Maximum snapshot size was 11.32 MB; median/max snapshot lock time was
23.5/168.7 ms and commit lock time 129.1/194.6 ms. Median correction age was
1.456 s, maximum 1.672 s; maximum executor queue wait was 0.896 ms. Queue capacity
is one running job with no pending queue. Whole-case time was 58.81 s versus
58.67 s control; publication p99 was 2625 ms versus 2412 ms. These observations
do **not** establish a throughput or tail-latency gain. Lock work and the
conservative drain remain barriers to streaming.

## Baseline and bounded protocol

Actual hardware: Windows, Intel i5-11400F (6 cores/12 threads), approximately
16 GiB RAM, GTX 1660 SUPER (6 GiB), NVIDIA driver 581.95. At admission RAM and
disk headroom were limited; a 1.5 GiB disk reserve and 2 GiB campaign artifact
cap accompany the agreed four-hour serial benchmark budget. Existing unrelated
processes were left running. Timing differences need repeated paired evidence.

The CUDA baseline interpreter is
`C:/Users/Achita/.codex/worktrees/e824/VSLAM/.venv-performance-gpu/Scripts/python.exe`:
Python 3.12.14, NumPy 2.5.3, SciPy 1.18.1, OpenCV 5.0.0, Torch 2.7.1+cu126.
OpenCV, BLAS and OpenMP thread counts are one. Loops remain off. Ground truth
is read only after estimator shutdown. Stereo scale is fixed to one.

`results/slam-next-20261016/protocol.json` records the predeclared development
sequences 04/80 and 01/350, seeds 0/1/2, accuracy gates, resource limits and
sequence 06 as campaign holdout. Sequence 06 is not historically untouched.
The frozen-root cProfile cases are diagnostic, not paired uncached timing.
No source modification is permitted during a running case; every case records
before/after source hashes, exact command, timeout, PID and completion status.
For both seed0 prefixes, candidate-code legacy defaults reproduce the frozen
root's pose files, online pose files and sparse export byte-for-byte. Profiled
baseline timing is excluded from the uncached timing pairs.

The fresh 01/350 profile attributes 135.36 s inclusive to local BA, 91.72 s to
LSMR, 55.62 s to sparse stereo verification, 48.85 s to SIFT, 40.44 s to dense
disparity, 40.44 s to ownership conflicts, and 28.6 s to CUDA matching. Numerical
differentiation across solvers consumes 17.61 s; observability consumes 4.63 s.
BA residual callbacks occurred 20,800 times. **Nested times are not additive.**
These measurements justified testing analytic derivatives but also limited
their plausible pipeline benefit. SciPy's `nfev` omits finite-difference calls;
the opt-in profiler counts actual residual callbacks. [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).

## Hypotheses and decisions

| Evidence / function | Falsification test | Change / expected benefit | Result |
|---|---|---|---|
| Numerical derivatives cost time in `local_bundle_adjustment` | Independent central differences, then full trajectories and acceptance decisions | Raw CSR analytic derivatives; speed | Math tests pass; first 04/80 seed0 trajectory fails equivalence and accuracy gates. Keep experimental. |
| Recency selection can omit connecting cameras | Same observation and compute budgets versus recent selection | Connected neighborhood; accuracy | The 4,000 cap skips BA; the 12,000 follow-up worsens 01/350 rotation drift 16.63%. Reject promotion. |
| Ownership scan repeatedly allocates singleton sets | Frozen oracle with duplicate IDs, three claimants, mutable observations, custom hooks; exact complete runs | Scalar first-owner claims; speed/memory | Exact first two prefix pairs, but no timing win; not promoted. |
| Singleton support checks call `allclose` against themselves in `_unique_supported_feature_rows` | Finite/invalid/alias oracle tests and complete trajectories | Skip redundant finite singleton comparisons; speed | All six prefix pairs exact; median whole-case gain exceeds 6% on both workloads. |
| Synchronous BA delays publication | Snapshot versus synchronous exact outputs; controlled failures, real queue/drain statistics | Private worker and atomic commit; latency path | 04/80 seed0 corrected poses equal. No unrestricted asynchronous tracking claim. |
| Sparse image checks consume substantial time | Identical image patches, score/argmax errors, CPU decisions, synchronized whole component timing | Batched Torch/CuPy NCC; speed | Shadow comparison only; no GPU decision accepted without an error envelope. |

The initial connected and recent-budgeted results are identical on 04/80 seed0:
only their first three BA requests fit the traversal budget. This does not test
the potential of Good Graph, nor demonstrate a better local problem.
[Good Graph](https://arxiv.org/abs/2008.10123) motivates information-aware
selection but does not justify treating skipped work as an equivalent speedup.

A separate follow-up branch, `codex/slam-next-selection` at `0295ad9`, exposes
`--bundle-max-candidate-landmarks` without changing its 4,000 default. Its
parameter-wiring and admission tests pass: 493 passed, 2 optional tests skipped.
The [declared follow-up](slam-next-evidence/selection-followup-protocol.json)
compares recent-budgeted and connected selection at 12,000 candidates, retaining
6,000 residual rows and 40,000 observation/index limits. On 04/80 seed 0 both
accept all nine BA updates and choose identical camera neighborhoods. Both
recover the original control metrics exactly. Whole-case time is 60.766 s for
recent-budgeted and 64.313 s for connected. This resolves the first admission
failure but provides no accuracy gain, and does not justify the selection cost.
The 5.84% whole-case regression exceeds the investigation threshold. Recorded
selection time totals 0.774 versus 0.798 s, only 24 ms apart, so selection
overhead does not explain the 3.55 s wall-time gap. A single pair does not
establish its cause; no causal slowdown or speed benefit is claimed.

On 01/350 seed 0, recent-budgeted again reproduces the frozen control's poses,
online poses and map exactly. Connected selection first differs at frame 188,
where it cannot find a connected neighbor for the newest camera. It selects
smaller neighborhoods at frames 192 and 196. Across the run it accepts 49 BA
updates versus 63 for recent-budgeted, with 71 explicit `no_connected_neighbors`
rejections. These are connectivity failures, not exhausted traversal limits.

| 01/350 seed 0 | Recent-budgeted | Connected | Relative change |
|---|---:|---:|---:|
| Aligned ATE m | 7.226752 | 7.173267 | -0.74% |
| Raw ATE m | 23.139134 | 24.281470 | +4.94% |
| Translation drift % | 4.368837 | 4.476578 | +2.47% |
| Rotation drift deg/m | 0.009796 | 0.011424 | +16.63% |
| Whole-case seconds | 327.765 | 336.438 | +2.65% |

This fails the declared accuracy gate. **Reject promotion and stop this route**;
no additional seed sweep, larger cap or combined fast/connected run is justified
by this result. Reduced neighborhood support and skipped updates accompany
the regression, but this experiment does not separately identify their causal
contributions. A connected-graph heuristic alone is not an information-aware
selector. The optional follow-up remains isolated on its own branch.

Analytic 04/80 seed0 first BA final costs differ by roughly 1.1e-7 and the
iteration count changes from 26 to 25. Subsequent front-end decisions diverge.
Final aligned ATE rises from 0.078897 m to 0.167118 m, while translation drift
falls from 0.411509% to 0.237423%. This is a mixed algorithmic outcome, not an
equivalent numerical refactor; the accuracy guard remains unchanged.

## Retained speed result

The finite-singleton shortcut preserves final poses, immutable online poses,
sparse exports, per-frame tracking records and BA acceptance decisions exactly
in all six fresh paired prefix runs. Whole-case time includes startup, export
and shutdown; the table reports percentage reductions relative to each seed's
control, with positive values indicating improvement.

| Workload | Seed 0 | Seed 1 | Seed 2 | Median |
|---|---:|---:|---:|---:|
| 04 / 80 frames | 1.89% | 9.55% | 6.51% | 6.51% |
| 01 / 350 frames | 6.67% | 6.31% | 5.82% | 6.31% |

Median p50 publication-latency reductions are 10.30% and 9.32%, respectively;
p95 reductions are 2.77% and 2.30%. Tail latency is mixed: median p99 worsens
1.11% on 04 and improves 3.45% on 01. In 04 seed 0, p99 worsens 6.02%, beyond
the investigation threshold. The slowest candidate frames (37, 75, 50) all
perform unchanged BA work; frame 37 rises from 2400.63 to 2711.86 ms despite
identical solver decisions. The three p99 changes span a 6.02% regression to
a 5.12% improvement. These runs cannot isolate the timing variation's cause,
and do not establish a tail-latency improvement. The speed claim is limited to
the repeated whole-case results above.

Full04 (271 frames) and full01 (1,101 frames), seed 0, also reproduce the
source-verified archived control's final poses, online poses and sparse export
byte-for-byte. Full01 retains 71.971679 m aligned ATE, 292.754327 m raw ATE,
7.814447% translation drift and one lost frame. Full04 retains 0.535873 m
aligned ATE, 1.293601 m raw ATE, 0.633784% translation drift and no loss.
These are correctness comparisons against archived controls; their historical
runtime is excluded from causal speed comparisons. The new full cases took
202.86 s and 1457.06 s whole-case time, respectively.

The campaign holdout full06 pair (1,101 frames, seed 0) is exact for final and
online poses, sparse export, tracking records and all 182 BA acceptances.
Both runs have 1.657357 m aligned ATE, 3.129881 m raw ATE, 0.858358%
translation drift and no lost frames. Whole-case time falls from 1127.203 to
1062.921 s (5.70%). Publication p50/p95/p99 falls from 704.33/2941.82/3271.22
to 648.90/2841.77/3202.58 ms. Peak process memory is 1436.69 versus 1436.84 MB.
This is one full-sequence pair, not a repeated timing distribution or proof of
real-time operation. The sequence was untouched during this campaign's
development, but not guaranteed untouched by all historical project work.

## Research decisions that did not justify a new live rule

The archived full01 trajectory was inspected beyond the prefixes, using its
verified source archive and evaluator-only reference. Initial-frame-anchored
position error grows from 36.8 m at frame 300 to 154.4 m at 499, 325.5 m at 699,
and 498.4 m at 899. Frame 507 is lost and 508 recovers; the largest consecutive
online rotation error is 2.55 degrees at 508. These are different conventions
from SE(3)-aligned ATE. Between frames 200–499, many BA requests fail for
insufficient observations or unobservable image geometry. Fixed-world residual
counts are usually small or zero, so the saved evidence does not support a
general claim that fixed points dominate these failures. Drift continues while
tracking reports success. Saved reports lack near/far support, parallax and
per-track survival histories; the report explicitly leaves those mechanisms
unresolved. This diagnostic is in `historical-full01-drift/drift.csv/json`.

The existing observability test measures raw geometric rank. Earlier saved
robust-curvature experiments and failed uncertainty experiments were inspected
before choosing new work. No demonstrated causal failure justified adding a
conditioning veto or a pose prior. IRLS weights and local robust curvature
remain distinct: for whitened scalar residual r and scale C, z=(r/C)^2,
IRLS uses rho'(z), while local curvature uses rho'(z)+2z rho''(z). Both camera
and landmark blocks must be weighted before nuisance elimination. SciPy clips
its robust Jacobian scaling; its modified normal matrix is not a calibrated
uncertainty estimate. Damping does not add measurement information.

Prior evidence is retained at
`results/recovery-campaign/20261006T003837Z/own-python-robust-curvature-report.md`
and its `verification.json`: all six declared initial/result states had equal
raw and Huber reduced camera ranks (24,18,24 per saved problem), with central
differences checked on 2,184 variable columns. This narrowly supports stopping
that predeclared route, not a claim that conditioning never matters. The current
installed SciPy 1.18.1 implementation was also inspected: it floors the local
curvature multiplier at EPS, takes its square root, and separately rescales
the residual by rho' divided by that factor.

For fixed rectified calibration and primitive measurements (uL,vL,uR), let
d=(uL-uR)-(cxL-cxR), Z=fx*b/d, X=(uL-cxL)*b/d,
Y=(vL-cyL)*fx*b/(fy*d). The first-order Jacobian is

```text
        [ b/d-X/d      0          X/d ]
J_xyz = [   -Y/d   fx*b/(fy*d)    Y/d ]
        [   -Z/d      0          Z/d ]
Cov_xyz = J_xyz Cov_(uL,vL,uR) J_xyz^T
```

Treating uL and derived disparity as independent omits their correlation.
Noise calibration and uncertainty-aware fixed-map pose refinement remain
separate prerequisites. Joint pixel BA already represents uncertain landmarks
through its variables and geometry; adding another depth penalty risks double
counting. [Uncertainty-aware PnP](https://arxiv.org/abs/2107.03890).

LSMR remains the measured dominant BA cost. A future block/QR solver must
preserve damping, gauge, rejection rules and the float64 oracle, with small
point solves and back-substitution. The present trajectory sensitivity argues
against combining it with a manifold change. [Square-root BA](https://arxiv.org/abs/2103.01843).

The worker follows PTAM's separation principle while retaining this project's
own estimator. A useful next concurrency step needs a proved correction rebase
for advancing tracking and bounded map work, beyond moving a synchronous call
into a thread. [PTAM](https://www.robots.ox.ac.uk/~lav/Papers/klein_murray_ismar2007/).

SIFT remains unchanged. XFeat/LightGlue or ORB features would require explicit
descriptor dimensions, metrics, retrieval and persistent-track contracts.
Pairwise match counts do not establish SLAM accuracy. [XFeat](https://arxiv.org/abs/2404.19174),
[LightGlue](https://arxiv.org/abs/2306.13643).

## Optional GPU scope and dependencies

CuPy lives in `C:/Users/Achita/Documents/ChatGPT/VSLAM/.cache/slam-next-cupy`,
separate from baseline environments. Local pins: CuPy-CUDA12x 14.2.0,
NumPy 2.4.6, SciPy 1.17.0, fastrlock 0.8.3, cuda-pathfinder 1.8.3,
CUDA runtime 12.6.77 and NVRTC 12.6.85. Read-only package paths provide existing
Torch/OpenCV. All three component backends must run in this same environment;
cross-environment solver timing is not a causal CuPy comparison. No dependency
was added to the estimator's required installation.

The shadow kernel uses at most 128 image queries, chunks GPU work, caps temporary
workspace, retains float64 reductions, records device events and synchronized
wall clocks, and returns complete CPU forward/refinement/reverse decisions.
It is deliberately additional work. Compilation, setup, interpolation,
transfers and allocated/reserved pools are reported separately.
[CuPy performance](https://docs.cupy.dev/en/stable/user_guide/performance.html).
It does not use DLPack or share allocator ownership. Any later sharing needs
explicit lifetime and stream dependencies; zero-copy is not zero synchronization.
[CuPy interoperability](https://docs.cupy.dev/en/stable/user_guide/interoperability.html).

Actual-image component results (frame 50, 128 queries, 5 warm repeats per sequence,
separate backend processes):

| Sequence | OpenCV forward NCC median ms | Torch forward NCC including transfers ms | CuPy forward NCC including transfers ms | Maximum GPU/OpenCV score difference |
|---|---:|---:|---:|---:|
| 04 | 2.650 | 16.852 | 26.146 | 0.001393 |
| 01 | 2.665 | 15.075 | 19.266 | 0.001520 |

CuPy cold whole-shadow costs were 2741 and 661 ms, including context/compilation
and the complete CPU oracle. Warm whole-shadow medians were 70.9 and 54.2 ms.
Cold means a new backend process; the persistent compiler cache was preserved,
so the second sequence can reuse previously compiled kernels.
No forward argmax disagreement occurred in these two batches, but the score
differences are not a certified bound near acceptance thresholds. All final
decisions remain CPU decisions. **Reject this CuPy implementation for pipeline
adoption.** The negative result does not rule out a future fused kernel;
float64 reductions and small launch batches are costly on this GPU. GPU BA,
descriptor-buffer caching and a fused verifier remain deferred.

The main baseline environment passed **487 tests, with 2 optional CuPy tests
skipped** after the cleanup fixes. The isolated GPU environment exercises both
Torch and CuPy score tests separately: **16 passed**. Independent review found no blocking
defect in the final singleton shortcut, immutable worker contract or cleanup
fixes. None of these test results establish trajectory accuracy by themselves.

Validation includes central differences away from projection discontinuities,
stereo right-coordinate and principal-point-offset derivatives, near-zero
rotation, fixed camera/landmark factors, clipped/behind-camera fallback,
singleton aliases and invalid observations, immutable snapshot/read-set checks,
append-only pose growth, conflicting corrections, cancellation and cleanup.
The synchronous reference and background experiment retain separate published
and corrected trajectories.

## Remaining work, ordered by the evidence

1. Diagnose full01's weak intervals using calibrated noise, dimensionless pose
   scaling and landmark-eliminated weighted information. The existing raw-rank
   and archived robust-rank comparisons do not establish effective conditioning
   or covariance. Near/far support and track histories still need measurement.
2. Test uncertainty-aware fixed-map pose refinement and `joint_tracks` against
   `bounded_fixed`, with independently calibrated image noise and unchanged
   physical-observation ownership. Neither is implemented by this campaign.
3. If a local selection policy earns an accuracy gain at matched budgets,
   combine it with the exact singleton shortcut and repeat the complete gates.
   Failed analytic/selection variants must not enter a combined production path.
4. Address the measured LSMR cost with verified block or square-root elimination
   only after resolving trajectory sensitivity. Preserve the current chart and
   acceptance rules during that experiment.
5. Extend the worker beyond its next-frame drain only with a tested correction
   rebase contract. Measure lock work, map age and shutdown cost; the current
   prototype does not establish streaming throughput.
6. Revisit a fused GPU verifier or descriptor residency only with a measured
   break-even case. The tested CuPy component does not justify adoption.

This campaign does not implement calibrated covariance, new information-based
landmark scoring, Schur/QR solvers, GPU nonlinear BA, feature replacement or
unrestricted concurrent mapping. The decision report distinguishes these
deferred tasks from the working opt-in patches and completed experiments.

## Evidence and reproduction

Reviewable evidence is retained in [slam-next-evidence](slam-next-evidence/),
including the [protocol](slam-next-evidence/protocol.json),
[baseline environment](slam-next-evidence/environment.json),
[CuPy environment](slam-next-evidence/cupy-environment.json),
[unit-test log](slam-next-evidence/tests-final.log),
[GPU-test log](slam-next-evidence/tests-cupy.log), and
[full01 evaluator-only diagnostics](slam-next-evidence/full01-drift.json).

The local campaign directory contains `runs.json` with exact executable/argument
vectors and source hashes, original per-frame tracking and BA reports,
immutable `online-poses.txt`, corrected `poses.txt`, sparse exports,
`pose-latency.json`, profiler captures and logs. Latency is serial input-read
start to pose publication, not sensor-rate replay. Startup/export/shutdown costs
appear in whole-case time; pending work is joined before completion.
Whole-case memory reports process memory, not sampled peak GPU residency.
GPU component reports retain Torch allocated/reserved and CuPy pool figures;
they do not establish whole-pipeline VRAM savings. Inclusive cProfile costs
also do not resolve every transfer, synchronization or lock-wait component.

Replay one exact command into a fresh output directory, preserving all existing
results (run from the original workspace root):

```powershell
$case = (Get-Content results/slam-next-20261016/runs.json -Raw | ConvertFrom-Json) |
    Where-Object name -eq 'fast-01-350-s0'
$caseArgs = @($case.command | Select-Object -Skip 1)
$freshOutput = Join-Path $PWD 'results/slam-next-reproduction-01-s0'
if (Test-Path -LiteralPath $freshOutput) { throw 'Preserve the existing output; choose a fresh path' }
$caseArgs[[Array]::IndexOf($caseArgs, '--output') + 1] = $freshOutput
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& ($case.command[0]) @caseArgs
```

Generate compact CSV/JSON and standalone SVG comparisons without invoking an
estimator:

```powershell
python scripts/summarize_slam_next.py <campaign> --poses-root <reference-poses> --output <summary>
python scripts/inspect_saved_drift.py <saved-full01> --reference <reference-poses>/01.txt --output <drift-summary>
python scripts/benchmark_sparse_stereo.py --left <left.png> --right <right.png> --backend cupy --queries 128 --repeat 5
```

Run the main regression suite from the implementation worktree, using the
baseline interpreter above and a fresh temporary directory:

```powershell
& 'C:/Users/Achita/.codex/worktrees/e824/VSLAM/.venv-performance-gpu/Scripts/python.exe' -B -m pytest -q --tb=short --basetemp '<fresh-test-temp>'
```

For GPU score tests use the isolated environment's `Scripts/python.exe` with
`-B -m pytest -q tests/test_stereo_depth_accelerated.py` and a fresh
`--basetemp`. Reproduce the component measurements with each of `cpu`, `torch`
and `cupy` in separate processes of that same isolated environment, against
`sequences/04/image_0/000050.png` and its right image, then sequence 01.
Keep `--queries 128 --repeat 5` and the default disparity domain [0, 96].
Do not clear the persistent compiler cache when comparing the recorded cold
scope; a cache-empty cold result is a different experiment.

The historical mapper, raw VO and native C++ tables remain separately labeled
in `original-python-verified.md` and its JSON. Native seed0 full01 approximately
14.919 m aligned ATE and 1.870% drift are reference measurements from another
implementation/environment. They are not a promised target or evidence of a
language/CuPy speedup. Offline pose-graph output is not conflated with raw VO.

The final [CSV](slam-next-evidence/comparisons.csv) and
[JSON](slam-next-evidence/comparisons.json) contain all completed cases and
exact-output checks: 27 completed cases, one preserved cancelled case, and
unchanged runtime source hashes throughout every completed case. All nine
singleton-shortcut cases match final/online poses, sparse exports, tracking
records and BA acceptance decisions. Accounted profile and case runtime is
140.18 minutes, within the four-hour cap; unit-test and component setup time
is separate. Standalone plots cover
[04/80](slam-next-evidence/comparison-04-80.svg),
[01/350](slam-next-evidence/comparison-01-350.svg), and
[full06](slam-next-evidence/comparison-06-1101.svg).
[Exact commands and source hashes](slam-next-evidence/runs.json) also preserve
the intentionally cancelled analytic 01 case; it contributes no accuracy or
timing claim. Retain the singleton shortcut, retain the worker as a tested
handoff prototype, and reject accuracy/GPU promotion for the tested variants.
No native parity, real-time operation or full-dataset success is claimed.
