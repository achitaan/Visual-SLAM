# Monocular recovery implementation plan

Prepared 2026-10-23. This is a plan for subsequent work, not a record of completed
verification. The present session permits source research and candidate edits;
tests, imports, benchmarks, and SLAM execution remain deferred.

## Objective and ownership

Improve sustained monocular tracking and correct recovery on the room sequence
without sacrificing the desk behavior or admitting false poses. Establish what
changed using the current source baseline, rather than treating historical ATE
as a current measurement.

OpenCode remains the implementation and experiment owner. This plan and the
isolated candidate are review inputs; nothing has been sent to OpenCode or
applied to its checkout. Use the existing worktree and coordination policy when
execution resumes. Preserve monetary caps, the quota gate, disk admission,
serial heavy runs, and reproducible experiment evidence. The current quota gate
is CONSERVE; independent review should use the existing reviewer unless that
gate later allows a native consultant.

## Current deliverables and gaps

| Item | Status |
|---|---|
| Historical diagnosis, source inspection, primary-source research | Recorded in README.md and evidence/ |
| Final PnP consensus revalidation | Implemented in candidate; disabled by default |
| Recovery ranking by live 3D support and bounded fallback | Implemented in candidate; disabled by default |
| Additional older covisible triangulation references | Implemented in candidate; disabled by default |
| Evaluator flags and diagnostics | Implemented in candidate; unexecuted |
| Correctness, runtime, accuracy, and independent review | Outstanding |
| Scale-safe shared triangulation primitives | New review finding; not implemented |
| Multiple disconnected maps and verified merging | Design proposal only |

The candidate overlay targets `src/shared_slam.py`, `src/mapping_geometry.py`,
and `scripts/evaluate_shared_slam.py`. `manifest.json` records the exact baseline
and candidate hashes; `candidate.patch` is the integration artifact. Full files
in candidate/ depend on the rest of the repository and are not a runnable package.

## 1. Reconcile the candidate and resolve numerical prerequisites

Before integration, compare the receiving checkout with the manifest and inspect
intervening work. Port individual hunks deliberately if the baseline differs;
do not replace the receiving files wholesale. Keep all three switches separate
and false by default. Preserve existing recovery rollback and physical-feature
ownership fixes already present in current source.

Review the existing `triangulate()` angle calculation before promoting the
covisible-reference option. It computes the cosine using
`dot(ray1, ray2) / max(norm(ray1)*norm(ray2), 1e-12)`. For two identical rays
`(0, 0, 1e-7)`, the true angle is zero, but this expression gives cosine 0.01,
hence a large nonzero angle. This is an algebraic counterexample to the angle
calculation's scale invariance, not evidence that an actual SLAM point passed
every triangulation gate or that this caused the historical failure.

Design a separate correction using finite, nonzero, robustly normalized rays,
with explicit rejection of degenerate vectors. Normalize without introducing
another fixed world-length floor or causing overflow in the norm. Preserve the
intended angular threshold. Review the shared projection depth floor separately;
do not silently change stereo behavior as a side effect. The current candidate
only changes final monocular PnP projection, not these shared primitives.

Deliverable: reviewed integration diff and a decision on the triangulation
prerequisite. Hold the older-reference option if that prerequisite is unresolved.

## 2. Establish correctness before sequence comparisons

These are future verification tasks. No test is requested to run during the
present source-only session.

| Mechanism | Required evidence before a sequence run |
|---|---|
| Disabled path | Existing solver call shape preserved; default monocular and stereo behavior unchanged under the established deterministic setup |
| Final consensus | Returned IDs come from the original RANSAC set; each satisfies finite projection, positive depth, and the pixel gate at the returned pose; support uses the original input denominator; final count, coverage, and median gates hold |
| Consensus edge cases | Correct rejection after pruning below the support gate; nonfinite output; exact threshold boundaries; at most one extra refinement per hypothesis; seed failure still permits independent PnP |
| Recovery | Empty/invalid pools abstain; usable 3D support drives ranking; the configured input floor above 20 is honored; identical pools do not consume duplicate slots; at most five probes per pass and ten per call; outcome, primary/fallback, and winner diagnostics agree with actual calls |
| Recovery transactions | Failed probes and exceptions restore landmark misses and accepted tracks; only the selected winner is committed; map-lock behavior is reviewed for concurrent corrections |
| Covisibility | Current and older membership have reciprocal observation records; stale/deleted IDs are ignored; original recent-reference order is retained; extra count is bounded by bundle_window; physical endpoints are not reused |
| Triangulation geometry | Known camera/point geometry, zero baseline, pure rotation, nearly parallel rays, negative depth, and positive global rescaling preserve the intended geometric decisions |
| Export/CLI | Flags reach configuration, stereo rejects incompatible switches, and diagnostics serialize without changing existing fields' meaning |

Use manufactured geometry or analytically derived expected results for numerical
checks, not outputs copied from the candidate. Separate a single projection/filter
invariance check from the stronger claim that RANSAC, refinement, and the entire
pipeline behave identically under similarity transforms. Audit ownership and
rollback on failure paths as carefully as on successful recovery.

Deliverable: concrete correctness evidence, any remaining failures, and a fresh
independent review. Passing this stage does not establish improved trajectory accuracy.

## 3. Run bounded paired comparisons when execution is permitted

Start with the current baseline with all three options off. Fix the dataset
versions, complete sequence ranges, calibration, feature budget, loop/BA policy,
software/runtime versions, and seeds across each pair. Keep ground truth confined
to evaluation and visualization; it must not enter tracking or candidate selection.
Construct a fresh map for each run. Disabling an option on a map already changed
by that option is not a baseline or a rollback of its accumulated effects.

Run the first pair with seed 0, one candidate option enabled at a time, on both
desk and room. The order is consensus, recovery, then older covisible references
after its numerical prerequisite. Reuse an unchanged matching baseline only when
all relevant inputs and source hashes match. Review each bounded batch before
starting the next. Do not start a large automatic sweep.

Before each batch, record the hypothesis, comparison, estimated runtime, disk
requirement, stop criteria, and resource ledger entry. Obtain runtime estimates
from existing evidence or an authorized timing pilot; this source review supplies
no measured cost. Keep heavy runs serial. A disk/quota or accuracy stop is a
recorded outcome, not a reason to silently omit that condition.

For each condition report:

- Full-sequence tracking coverage, longest consecutive loss, and recovery events
  separated by direct tracking and ranked primary/fallback recovery.
- All-frame ATE including held poses, accepted-frame error with its alignment
  rule, and the exact evaluated frame count. Include an intersection-frame
  comparison so a method cannot appear better simply by rejecting hard frames.
- Online and subsequently corrected trajectories separately where applicable;
  do not conflate loop-corrected output with online tracking quality.
- Inlier pruning, probe counts, reference choices, new-landmark retention, and
  frame latency. A larger point count alone is not an improvement.
- Every failed or aborted run and every enabled option, with source hashes.

For the main comparison, fit one documented full-sequence Sim(3) per run and
reuse it for that run's all-frame, accepted-frame, and intersection-frame
residuals. Report a separately refitted accepted-only alignment only as a labelled
supplement. Otherwise changing the evaluation subset also changes the coordinate
fit and can hide the effect of tracking failures. Ground-truth alignment remains
an offline scoring operation, never a source of online scale or pose updates.

Set numeric accuracy/coverage tolerances before examining candidate results,
using baseline variability and the existing project accuracy gates. Do not invent
those tolerances from a desired outcome. Investigate any suspected false recovery
or abrupt pose jump rather than accepting improved coverage at face value.

Repeat promising paired comparisons with predeclared seeds 1 and 2. These are
small screening repetitions, not a statistical-significance claim. Preserve the
seed-0 results of rejected candidates. Only then evaluate a justified combination;
individual improvements do not establish that their interaction is beneficial.
Desk and room have informed this design, so broader generalization remains unproven
without a separately chosen evaluation sequence under the project scope policy.

Deliverable: a complete comparison table, saved trajectories and diagnostics,
and an explicit retain/revise/reject decision for each option. Keep options off
until correctness and accuracy gates are satisfied.

## 4. Choose the next architecture from the observed failure mode

| Observed outcome | Next bounded action |
|---|---|
| Usable map support existed but retrieval missed it | Retain only verified recovery improvements; address search/lock latency with measured evidence |
| Tracking survives longer but new points disappear quickly | Inspect parallax, relative-pose quality, observation consistency, and landmark survival before adding more points |
| Many image features but no usable mapped 3D support through novel views | Prepare the disconnected-map design below |
| Coverage increases while pose accuracy worsens | Reject promotion and diagnose false recovery or inconsistent geometry |
| Candidate appears unchanged or its branch is never exercised | Confirm the intervention and diagnostics; do not interpret an unused flag as a successful algorithm |

An atlas is a separate implementation milestone, not a quick reset. First define
map IDs and per-map gauges; retain the old map while starting an independent
initializer after persistent loss. Keep unconnected trajectory segments explicit.
Specify geometrically verified Sim(3) overlap/merge criteria, a single merge
transaction, landmark/observation remapping, stale-worker cancellation, rollback,
and map-aware exports before writing merge code. Never attach a new map to the
last held pose merely to make the trajectory look continuous.

Proceed only if the evidence shows that missing mapped support is the remaining
limitation. Better retrieval cannot recover landmarks that were never observed.

## First handoff

Give OpenCode the report, plan, candidate.patch, and manifest together. The first
implementation packet should cover baseline reconciliation and the smallest
correctness change, with the rest kept as separate options. The no-execution
constraint remains in effect until the user changes it. This document itself
does not start, queue, or authorize a benchmark run.
