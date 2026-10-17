# Bounded frontend preparation

The current source reduces whole-case time by a median **21.8% on 04/80**
and **21.0% on 01/350**, across seeds 0/1/2, relative to the already optimized
singleton control. All six pairs preserve exported final/online poses and sparse
maps byte for byte; tracking, map observations, BA acceptance and evaluator
metrics are exact. This is
an opt-in throughput improvement: actual input-read-to-pose latency can worsen.
No full-sequence, improved-accuracy, native-parity or real-time claim follows.

| Evidence / function | Falsification test and change | Decision |
|---|---|---|
| SIFT/disparity occupy substantial serial time in `SharedSlam._extract` | Private image-only preparation; exact complete trajectories, map observations and acceptance decisions | Faster checked prefixes; retain as a throughput candidate pending wider validation |
| A future input can wait behind current BA | Measure from actual input read, including queue age and shutdown | Latency can worsen; do not call reduced consumer service time a publication gain |
| `OrderedFrameInput.take(t)` loads t+1 before returning t | Hold future source availability while publishing current pose | Separate producer-owned input experiment; no inherited throughput claim |
| `refine_stereo_map_pose` returns a fit influenced by subsequently rejected rows | Known-pose manufactured case, then one fixed-survivor refit under unchanged gates | Mechanism reproduced, real-data accuracy failed; reject unchanged |

This experiment overlaps one future frame's SIFT extraction and dense disparity
with the current frame's original tracking and synchronous local BA. It retains
the custom estimator, its stereo measurements, matching, recovery, optimization
and pose publication order. The opt-in flag is `--prefetch-frontend`; defaults
remain unchanged. Loops must be off. No dependency or environment was added.

`FrontendPreparer` creates private SIFT and StereoSGBM instances from the live
parameters, including SGBM mode. Only image operations run in its single thread.
The tracking thread loads images, so the mutable `ImageSequence` cache is never
shared with the worker. One outstanding future bounds the queue. Immutable
packets bind their frame, calibration and configuration, and can be consumed
once by their submitting owner. The owner installs the current disparity and
executes the existing stereo measurement and support capture before tracking.
Frame t never uses frame t+1 measurements or map state. Cancellation joins
running work; errors are raised at the corresponding ordered frame.

Admission requires the original SharedSlam SIFT detector and OpenCV SGBM.
Custom/replaced objects retain the direct path. Images are limited to two
million pixels each and 16 MiB combined input, with 20,000 actual feature rows
and a conservative 512 MiB working-buffer estimate. This estimate is not a
native allocator resident-memory guarantee; actual peak process memory is
reported separately. Published packet storage is bytes-backed and read-only.

The prior 01/350 profile records 48.85 s SIFT and 40.44 s disparity, inclusive.
It establishes an opportunity, not a predicted additive speedup. Independent
owned arrays are consistent with the [NumPy thread-safety guidance](https://numpy.org/doc/stable/reference/thread_safety.html)
and [SciPy thread-safety guidance](https://docs.scipy.org/doc/scipy/tutorial/thread_safety.html).
The installed OpenCV 5.0.0 path is checked against the existing direct oracle.

The Lane override applies only to this SLAM continuation: 24 total calls,
preserving the original eight ledger entries and unknown token counters.
Independent review, integrity checks and two retries per packet remain in
force. The cumulative serial run allowance is 21,600 seconds, including the
14,298.872 seconds already spent. No signed plugin or global profile was edited.

## Verification and measurement

The focused worker suite passed 38 tests. Application/frontend checks passed
36 tests; the complete suite passed **530 tests, two optional skips**. A subsequent
writable owner-descriptor copy passed 44 focused preparation/application tests;
the immutable transport remains unchanged. These
include actual grayscale/color/empty-feature OpenCV comparisons, overlapping
sequence equivalence, single-use/configuration/image admission, bounded work,
owner loading, deferred future input errors, cancellation and CLI cleanup.
An independent reviewer found no runtime blocker and identified two launcher
admission issues, corrected before accepting results: failed process/source/
coverage validation cannot become `completed`, and full-frame requests resolve
their true coverage before resource admission.

The initial 04/80 launch stopped before frame0 because the evaluator's export
reserve exceeded available disk space. Its 1.359 seconds remains in the ledger
as a failed attempt, never a benchmark. Lossless NTFS compression preserved
every audited file's SHA-256 and modification time; no result was deleted.

The 04/80 current-source paired whole-case times are 58.422→42.906 seconds
(seed0), 56.296→44.031 (seed1), and 53.453→43.141 (seed2). The last pair spans a
storage-admission interruption between arms; no case includes the intervening
storage work. An earlier source's pilot pair, 57.125→44.594 seconds, remains
separate from the current-source results. The source change restores writable
owner descriptors for native consumers; the packet stays immutable. Both arms
can still emit an existing Torch warning from other read-only descriptor paths.

| Sequence / frames | Seed | Control s | Prefetch s | Time reduction | p95 latency change | p99 latency change |
|---|---:|---:|---:|---:|---:|---:|
|04 / 80|0|58.422|42.906|26.6%|+3.4%|+3.0%|
|04 / 80|1|56.296|44.031|21.8%|+14.2%|+18.5%|
|04 / 80|2|53.453|43.141|19.3%|+18.2%|+16.9%|
|01 / 350|0|330.219|267.438|19.0%|+17.8%|+16.0%|
|01 / 350|1|310.421|242.078|22.0%|+5.5%|+5.4%|
|01 / 350|2|322.250|254.641|21.0%|+10.6%|+5.6%|

All twelve current-source cases have zero losses and complete requested coverage.
These are one run per arm/seed, not independent sequence replications or a
confidence interval. Whole-case throughput ranges from 1.37–1.50 to 1.82–1.86
frames/s on 04, and 1.06–1.13 to 1.31–1.45 frames/s on 01. Peak process memory
ranges from 966–1,220 MiB for control and 974–1,226 MiB for prefetch; these
process peaks do not measure either GPU allocator's pool. The earlier pilot had
p95/p99 changes of +13.1%/+10.4%. Source versions are retained rather than
pooling the pilot as a current-source repeat.
The slowest pilot frames all coincide with current or immediately preceding BA.
For frames immediately following BA, median time before consumer entry is
2.299 seconds; for frames associated with neither it is 0.208 seconds. This is
an observational queue/BA association, not a separate causal BA experiment.
The current-source 01 seed 0 audit also shows this association: median time
before consumer entry is 2.104 s immediately after BA versus 0.330 s with
neither current nor preceding BA. Its single slowest frame, 264, belongs to
neither group, so BA does not explain every tail event. The
[per-frame tail audit](frame-pipeline-evidence/slam-frame-pipeline/prefetch-01-350-s0-tail-audit.json)
retains those exceptions.

Acceptance requires
byte-exact final and online poses, sparse map, tracking records and BA decisions,
then at least 5% lower whole-case time on 04/80 and 01/350 before repetition/full
runs. All cases retain every input frame. Startup, producer join, mapper shutdown
and exports count. Input-read-to-publication latency includes preparation and
queue age; consumer service time is a separate diagnostic. These are offline
lookahead measurements, not sensor-rate streaming or real-time claims.

These are development prefixes. Sequence06 is reserved for this candidate but
has historical baseline measurements; it is not historically untouched data.
No new raw-VO or offline-graph sweep has been made. The historical native C++
full01 result remains a separate implementation/environment reference, as
documented in [the original measurements](original-python-verified.md) and
[the prior implementation report](slam-next-implementation.md). Its runtime
does not establish a causal Python or CuPy speedup. The earlier CuPy NCC shadow
experiment remains rejected on measured overhead; no CuPy path was adopted here.

The legacy `_extract` timing covers only direct extraction. Worker extraction
and disparity are recorded in `frontend_preparation.preparation_seconds`, with
consumer waits, result age, completed/cancelled/discarded counts, and byte maxima.
These stages overlap and cannot be added to whole-case wall time. The checked
completed pairs have capacity1, no growing backlog and no discarded input work.
Local BA remains synchronous; this does not implement concurrent map mutation.

The offline adapter synchronously loads the following image before returning
the current packet. It therefore cannot claim publication independence from
future input availability. A separate `codex/slam-streaming-input` experiment
addresses this contract with one source-owning producer. Its tests and source
must be assessed separately; the six timing pairs above belong to `fd93be3`.

## Reproduction and retained evidence

The machine is an i5-11400F (6 cores/12 threads), 16 GiB RAM, GTX 1660 SUPER
(6 GiB VRAM), driver 581.95, on Windows. The existing GPU environment uses
Python 3.12.14, OpenCV 5.0.0, NumPy 2.5.3, SciPy 1.18.1 and Torch 2.7.1+cu126.
OpenCV, OMP, MKL and OpenBLAS each use one thread. No environment was changed.
KITTI images are actual local files. Ground truth is opened only by evaluation,
after shutdown; stereo alignment uses SE(3), with scale fixed to one.
Raw ATE compares recorded translation coordinates directly, without a posthoc
alignment or an additional initial-pose fit. Segment drift uses the existing
KITTI evaluator; CSV retains segment counts. Consecutive-frame RPE includes
every requested original frame, including held poses.

Source commits: `3358465` (private preparation), `87ea0f9` (application handoff),
and `fd93be3` (writable consumer descriptors). The control uses the same source
and original direct processing; `--fast-supported-rows` is enabled in both arms.
This measures an additional gain over that existing optimization. It is not a
new timing comparison against the frozen original or historical native engine.

Every exact invocation, source SHA-256, environment override, deadline, elapsed
time and terminal status is retained in [pipeline runs](frame-pipeline-evidence/slam-frame-pipeline/runs.json)
and [accuracy runs](frame-pipeline-evidence/slam-map-consensus/runs.json).
The [predeclared protocol](frame-pipeline-evidence/slam-frame-pipeline/protocol.json),
[serial launcher](frame-pipeline-evidence/slam-frame-pipeline/launcher.py.txt),
and [earlier launcher](frame-pipeline-evidence/slam-frame-pipeline-run-v1.py.txt)
retain resource admission and failed attempts. Reproduction requires a fresh
output directory and the recorded commit/environment; replace only machine
paths. Do not execute the archived launcher from this documentation directory:
its root is intentionally resolved relative to the original `.cache` location.

From the `codex/slam-frame-pipeline` worktree, consolidate saved cases with the
existing evaluator-only summarizer (it never runs or tunes the estimator):

```powershell
$root = 'C:/Users/Achita/Documents/ChatGPT/VSLAM'
$py = 'C:/Users/Achita/.codex/worktrees/e824/VSLAM/.venv-performance-gpu/Scripts/python.exe'
& $py -B scripts/summarize_slam_next.py "$root/results/slam-frame-pipeline-20261016" --poses-root "$root/results/benchmark-batch/reference/poses" --output "$root/.cache/reproduced-frame-summary"
```

[Paired decisions](frame-pipeline-evidence/paired-decisions.json) contain all
16 exact-output checks for each pair, metric gates and latency deltas.
[CSV](frame-pipeline-evidence/slam-frame-pipeline/comparisons.csv) and
[JSON](frame-pipeline-evidence/slam-frame-pipeline/comparisons.json) retain
aligned/raw errors, segment drift, consecutive-frame RPE, memory, latency and BA.
`whole_case_fps` includes process startup, shutdown and exports; the older `fps`
field retains evaluator processing throughput and excludes that outer work.
[Plots](frame-pipeline-evidence/runtime-and-latency.svg) separate time from
latency. [Artifact hashes](frame-pipeline-evidence/artifact-manifest.json) locate
the retained full exports. [Budget accounting](frame-pipeline-evidence/resource-budget.json)
includes every owned attempted case; its disk headroom is a timestamped snapshot.
The original 2 GiB logical result cap is nearly consumed. Full runs require an
explicit cap extension and adequate physical reserve; none are implied here.

## Separate accuracy candidate: rejected

In `codex/slam-map-consensus`, commits `1a2d9b5` and `5024fd2` add optional
`--stereo-map-consensus-refit`. The existing map-pose fit uses Huber loss, then
culls inconsistent rows while retaining the pre-cull pose. That is a legitimate
algorithmic choice, but rejected scalar Huber observations can retain gradient
influence. The new candidate performs exactly one solve on the original surviving
rows, retains missing-right rows' left measurements, and requires strict same-
cohort cost reduction and every original geometric/support gate. It never
resurrects rows or changes uncertainty, priors, BA or physical ownership.

Known-pose manufactured near/far scenes reproduce the mechanism: translation
error 0.00561/0.05405 m falls to numerical precision, preserving112/120 rows.
This assumes correct fixed 3D points; it does not establish a real-map gain.
The focused suite passed41 tests on its first attempt. The full suite passed
**528 tests, two optional skips**, after updating the configuration oracle to
expect the new false default. The initial failed configuration check is retained.
Independent review also corrected candidate-versus-returned cost reporting
before tests and trajectory runs; fallback costs now describe the returned pose.

| 04/80 seed0 | Control | Fixed-consensus refit |
|---|---:|---:|
| Final aligned SE(3) ATE m |0.078897|0.136460|
| Raw unaligned ATE m |0.296706|0.358557|
| Translation drift % |0.411509|0.506697|
| Rotation drift deg/m |0.004079|0.003797|
| Online aligned ATE m |0.076953|0.133897|
| Lost frames |0|0|
| Applied BA |9|9|
| Whole-case seconds |57.516|60.219|

The real-data aligned ATE and translation drift regress about73% and23%.
Reject this candidate unchanged: no01 sweep, parameter rescue or combination
with the throughput change. Fixed-cohort fitting cost is not independent
validation. The manufactured mechanism is real; it did not predict improvement
on these development images, where map-point uncertainty remains unaddressed.
