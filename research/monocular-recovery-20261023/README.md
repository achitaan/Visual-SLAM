# Monocular room tracking: research and candidate implementation

Prepared 2026-10-23 during the requested 30-minute source-only session.

**Status: unexecuted research candidate. No tests, syntax checks, benchmarks,
SLAM runs, or candidate imports were performed. No accuracy improvement is
claimed.** The production `src/` and `scripts/` files were not edited. OpenCode's
implementation and experiment worktrees were left alone.

Start with [HANDOFF.md](HANDOFF.md) for the package contents and first review task.
The staged implementation and verification plan is in
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Its execution steps are future
work; the current no-tests/no-runs constraint remains in force.

## What the evidence changes

The room failure is not adequately explained by a generic lack of image
features. In the archived independent-PnP run, support for the existing map
collapses, the map stops growing, and tracking remains disconnected even when
the image again contains many features.

Selected records from `results/shared-slam/tumroom-independent-pnp-mono/run.json`:

| Frame | Detected features | Map matches | Accepted inliers | State |
|---:|---:|---:|---:|---|
| 185 | 547 | 134 | 104 | tracking |
| 194 | 253 | 27 | 25 | tracking |
| 196 | 439 | 24 | 16 | tracking |
| 212 | 307 | 31 | 19 | tracking |
| 213 | 314 | 24 | 0 | lost; 13 candidate inliers, below the gate |
| 250 | 1,435 | 3 | 0 | lost |
| 500 | 455 | 4 | 0 | lost |
| 1002 | 542 | 46 | 0 | lost; 11 candidate inliers |
| 1003 | 801 | 63 | 19 | recovered through direct map tracking |

Frames 213–1002 are 790 consecutive lost frames. Reading every saved record in
that interval showed map revision 265 throughout, and the saved keyframe list
contains no keyframe in the interval. Recovery at 1003 is labelled `relocalized`
because tracking resumed after loss; its recorded `pose_source` is
`flow_assisted_map`. This label does **not** establish that the ranked
relocalization routine recovered the pose.

The raw images at frames 185 and 212 show windows, broad low-texture surfaces,
and visible blur; frame 250 shows a detailed desktop. Frame 1003 again shows a
desk beneath windows. Those observations are consistent with losing mapped
support and later revisiting compatible appearance, but they do not establish
which correspondences were physically correct. No feature extraction or image
quality calculation was run in this session.

The published dataset description distinguishes sweeps over desks from a room
traversal that continues around the walls and closes a loop. Room therefore
demands more sustained map expansion and reuse. This is context, not proof of
the failure mechanism. [TUM dataset descriptions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

## Historical accuracy is not current accuracy

| Saved run | Frames | Lost frames | Recorded Sim(3) ATE |
|---|---:|---:|---:|
| `tum-desk-current` | 613 | 148 | 0.784 m |
| `tumdesk-independent-pnp-mono` | 613 | 141 | 0.199 m |
| `tum-room-full-mono` | 1,362 | 482 | 0.792 m |
| `tumroom-independent-pnp-mono` | 1,362 | 970 | 0.803 m |

The two room runs have nearly identical ATE despite very different tracking
coverage. A single ATE number is inadequate for judging recovery. Held poses
remain in these exported trajectories. Whole-sequence scale alignment cannot
reconstruct missing motion, and it can obscure which portions were usable.

The original plots used different arbitrary map units in each panel. The
ground-truth overlay was obtained by inverting each run's fitted Sim(3), so the
white trajectories can have different orientations and apparent scales even
for the same scene. Compare the recorded metre errors and tracking coverage,
not the raw grid coordinates across panels.

The `current` label in the archived desk figure is a historical label. These
four runs are not results from the current source snapshot. The independent
desk and room reports record the same `shared_slam.py` and
`mapping_geometry.py` source hashes; comparisons with the other two snapshots
also involve implementation changes. Copied evaluation reports and selected
tracking records are in `evidence/`.

## Three implemented candidates

The files in `candidate/` are complete edited source copies, with immutable
starting copies in `base/`. They form an overlay for a later isolated checkout;
they are not a standalone runnable package. `candidate.patch` uses normal
repository paths. Application to a different source revision requires review.

| Candidate file | Repository destination |
|---|---|
| `candidate/shared_slam.py` | `src/shared_slam.py` |
| `candidate/mapping_geometry.py` | `src/mapping_geometry.py` |
| `candidate/evaluate_shared_slam.py` | `scripts/evaluate_shared_slam.py` |

All three options default to false. The candidate evaluator exposes the flags
below, forwards them to `MappingConfig`, and rejects them with stereo input.
Existing exports already serialize the full mapping configuration, so later
results can identify which mechanism was enabled. These flags were not used
to execute anything in this session.

### 1. Revalidate PnP support at the returned pose

Option: `--monocular-refined-consensus`.

Current `_estimate_pose_hypothesis` obtains a RANSAC mask, refines the pose with
LM, and returns the original mask if median reprojection, positive depth, and
coverage pass. It does not require every returned inlier to remain inside the
original 2-pixel gate. A low median does not imply that all returned rows are
good; those rows subsequently affect associations, landmark misses, and BA.

The candidate filters the original mask using the refined pose, finite error,
positive depth, and the existing 2-pixel threshold. If any rows were removed,
it allows one additional LM fit, then filters again. It checks final support
count, fraction against the **original input count**, spatial coverage, and
median error. It never recruits previously rejected rows into the consensus.
This final check divides by the actual homogeneous depth, rather than a fixed
floor in arbitrary map units; nonfinite projections are rejected. Other
pre-existing projection uses retain their original behavior.

The wrapper still tries the seeded hypothesis first and independently retries
only if that hypothesis fails. Stereo callers and calls with the option off
retain the original path. New diagnostics report original RANSAC support,
pruned rows, and the number of extra fits.

This is a correctness-oriented hypothesis, not a promise of higher recall.
It may reject poses previously accepted near the support threshold. Its effect
on tracking survival is unknown. Conversely, pruning or refitting can rescue a
hypothesis rejected by the old whole-mask checks; this is not a strictly smaller
acceptance set. OpenCV documents refinement as updating pose
parameters; it does not return a replacement inlier mask.
[OpenCV calibration/PnP reference](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)

### 2. Search distinct usable recovery hypotheses

Option: `--monocular-recovery-fallback`.

The current default `PerformanceConfig(retrieval='current')` uses a descriptor
sketch shortlist. Exhaustive fallback exists for the indexed path, but not
for that default path. Moreover, `_recover_ranked` only probes the top five
keyframes ranked by physical descriptor support; some of that appearance may
have no surviving 3D landmark.

The archived independent-PnP implementation instead ranked every keyframe's
appearance before taking its top five. Thus approximate-shortlist omission
cannot explain that historical run. The mismatch between appearance ranking
and usable 3D support is present in both versions; the additional shortlist
fallback addresses a weakness found in the current source. These are separate
hypotheses, not a retrospective attribution of the 790-frame loss.

The candidate ranks live 3D-to-2D matches using the descriptor-bank and physical
identity rules used by `_track`. It excludes proposals that cannot meet the
existing 20-match recovery threshold, the configured tracking input floor when
higher, or three-cell coverage. It tries up to
five viable pools, then, only after failure, ranks the remaining map and tries
up to five additional pools. Identical live-landmark pools share one proposal,
and a pool already probed cannot consume a fallback slot under another
keyframe ID.

The existing `_recover_ranked` transaction remains responsible for rolling
back each probe's landmark-miss changes and installing only the winner. The
outer map lock keeps ranking, probes, and selection in one map epoch. The map
uses an `RLock`, so nested acquisition follows the existing calling model.
Failure diagnostics are retained without overwriting the primary track's
failure reason. Per-probe diagnostics distinguish geometry passing from final
selection.

Probes also identify their primary or fallback phase. Deduplicating equivalent
landmark pools deliberately trades repeated stochastic RANSAC attempts on the
same rows for broader geometric proposals; it does not prove that another fit
to the same rows could never succeed. Trying more distinct hypotheses also
creates more opportunities for false acceptance. Keeping the per-probe gates
unchanged is not a statistical guarantee of an unchanged false-recovery rate.

Recovery outcomes distinguish an empty keyframe map, no pool satisfying the
matching prerequisites, geometric rejection of every probed pool, and a search
stopped with viable fallback pools still unprobed. `unprobed_fallback_pools`
counts distinct eligible pools beyond that pass's five-probe cap. A successful
primary pass does not scan the fallback map. These labels describe the search,
not whether a physically correct pose exists anywhere in the scene.

The cap is ten PnP probes **per recovery call**, not a constant-time search.
Fallback descriptor ranking can inspect all keyframes and may be expensive.
Holding the map lock throughout that search also delays workers that need the
same lock. This trades worker concurrency for a coherent ranking/probe epoch;
its latency cost has not been measured. It cannot recover a view with no usable
connection to the existing map.

The distinction between candidate retrieval, geometric pose verification, and
local-map support is also present in the original ORB-SLAM2 implementation;
its numerical thresholds were not copied into this candidate.
[ORB-SLAM2 tracking source](https://github.com/raulmur/ORB_SLAM2/blob/master/src/Tracking.cc)

### 3. Give triangulation older observation-linked views

Option: `--monocular-covisible-triangulation`.

Both the archived and current code triangulate against a chronological window
of recent keyframes. In the archived room run, saved keyframes appear every
two frames from 176 through 196, and again at 206, 208, 210, and 212. With a
five-keyframe window, frequent insertion can make the available baseline very
short. Temporal proximity alone does not establish a useful triangulation
baseline or actual covisibility.

The candidate first processes the original recent references in their original
order. It then processes up to `bundle_window` older views selected by shared
live-landmark observations, requiring reciprocal stored keyframe membership.
Shared-landmark count ranks proposals; camera-centre separation breaks ties.
All new points still pass the existing physical-feature uniqueness,
unowned-feature, two-view cheirality, 1-degree parallax, and 2-pixel reprojection
checks. The candidate records unowned matches and accepted triangulations for
each reference, enabling later investigation of whether it creates usable
support rather than merely more points.

This is a bounded proposal expansion. It does not solve pure rotation, repair
incorrect relative poses, merge duplicated landmarks, or establish that an
older reference is accurate. Older poses may have more drift. The original
ORB-SLAM2 mapping implementation similarly distinguishes covisibility,
baseline adequacy, and geometric triangulation checks.
[ORB-SLAM2 local mapping source](https://github.com/raulmur/ORB_SLAM2/blob/master/src/LocalMapping.cc)

## Assumptions challenged and limits retained

1. **More detected features must restore tracking.** Frame 250 contradicts
   that shortcut: plentiful detections do not imply connections to the map.
2. **The best-looking desk mode is universally better.** Independent PnP has
   lower desk ATE but much worse room coverage than the older full-mono run.
   Do not replace seeded PnP globally based on the desk result.
3. **RANSAC inliers stay valid after optimization.** The pose changes during
   refinement; the candidate explicitly checks the final observation contract.
4. **A retrieval miss is a geometric impossibility.** Approximate appearance
   retrieval can omit a usable view. The candidate provides a second bounded
   geometric pass while preserving verification.
5. **More frequent keyframes guarantee better depth.** A chronological window
   can shrink in time as insertion becomes more frequent. More views at nearly
   the same centre do not supply depth information.
6. **A small pixel residual establishes a well-constrained trajectory.** The
   current BA observability check explicitly skips monocular validation.
   Fixing two poses removes scale gauge only when their geometry and observation
   connectivity actually constrain it. Near-coincident anchors can be weak.
   This session does not replace the BA gauge or observability machinery.
7. **Missing undistortion explains the room failure.** The current TUM loader
   already undistorts RGB images with Freiburg-1 calibration. Both requested
   scenes are Freiburg-1, and the numeric values match the dataset documentation.
   Calibration is hardcoded, so other Freiburg families would need explicit
   calibration selection; that is a separate issue.
   [TUM calibration documentation](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
8. **The same plane in a plot is the floor plane.** X/Z is only a coordinate
   projection. Original monocular map axes and camera orientation need not
   define a physical top-down view. No gravity alignment is available here.
9. **A `flow_assisted_map` label proves optical flow supplied the recovery.**
   That label describes a code path. At frame 1003 the saved descriptor count
   equals the total match count. The current code retains the last accepted
   tracking image through loss, so a later flow attempt can span many frames;
   that deserves explicit age diagnostics, but these records do not establish
   stale flow as the cause of either failure or recovery. No flow policy was
   changed on that assumption.

## The larger architectural limitation

Once the current monocular system has a map, unsuccessful frames try tracking
and relocalization against it. They do not create an independent new map of
previously unseen views. Lowering acceptance thresholds cannot supply missing
3D information. This is the main limit of the three bounded candidates above.

The stronger long-term design is an atlas: retain the old map, initialize a
new local map after persistent loss, and geometrically verify a Sim(3) merge
when overlap returns. ORB-SLAM3 and ORBSLAM-Atlas explicitly address long loss
using this approach. This is architectural research, not code imported from
those projects. [ORB-SLAM3 paper](https://arxiv.org/abs/2007.11898),
[ORBSLAM-Atlas paper](https://arxiv.org/abs/1908.11585).

For this repository, that would require map IDs on poses and observations,
independent scale gauges, cancellation/version checks for asynchronous workers,
one authoritative merge transaction, and exports that distinguish disconnected
trajectories. A newly initialized submap must not simply be attached to the last
held pose or scored as an already connected global trajectory. No atlas or
reset behavior was added here.

## Static review and outstanding verification

### What the scale argument does and does not establish

For a world point `X`, camera centre `C`, and camera-to-world rotation `R`,
the camera coordinate is `R.T @ (X - C)`. Under a common positive similarity
`X' = s Q X + t`, `C' = s Q C + t`, and `R' = Q R`, this becomes
`s R.T @ (X - C)`. Dividing homogeneous image coordinates by their actual last
coordinate cancels `s`; positive depth also preserves its sign. Thus, in exact
arithmetic, for the same candidate row IDs and a corresponding transformed
pose, one application of the new inlier filter uses the same pixels, errors,
support fraction, and spatial cells. This does not cover the optional LM refit.
Likewise, camera-centre distances multiply by `s`, preserving their ordering
as covisibility tie-breakers. This assumes `s > 0` and an orthogonal rotation
`Q`; a reflection is not a camera rotation.

This is an algebraic argument about those two operations, not a proof of
whole-pipeline similarity equivariance. It does not establish that RANSAC/LM
returns the corresponding transformed pose, that fixed thresholds elsewhere
are scale independent, or that finite-precision decisions near boundaries
remain identical. Extreme rescalings can overflow or underflow. The candidate
rejects nonfinite projection outcomes but has no demonstrated conditioning
bound, and the pre-existing projection and triangulation code was not rewritten.

### Review scope

Reviewed source paths: configuration, evaluator forwarding, seeded/independent
PnP retries, final inlier IDs, recovery selection/rollback, keyframe creation,
landmark ownership, and diagnostic serialization. Revisited the candidate
against empty pools, duplicate pools, failed probes, nonfinite refined poses,
threshold boundaries, pure rotation, and disabled/stereo branches by reading
the code. These are manual reasoning checks, not executed evidence.

Before any promotion, missing evidence includes actual import/CLI compatibility,
manufactured geometry checks for returned inliers and scale/frame equivariance,
recovery rollback behavior under exceptions, physical observation uniqueness,
disabled-path/stereo equivalence, and measured monocular tracking and accuracy.
None of those checks was run or claimed to pass. The default path preserves the
private pose solver's original call shape. Adapters exercising the enabled
consensus path must support its new keyword argument.

Any later evaluation should report complete-sequence tracking coverage and
contiguous loss, all-frame ATE, accepted-frame error with clearly stated
alignment, and online versus subsequently corrected poses. It must disclose
failures and every option enabled. Fewer lost frames alone is not sufficient:
false recovery is worse than honest abstention. Current measurements are
missing, so this work is a candidate implementation and a diagnosis, not a
qualified algorithm improvement.

## Suggested decision order for a later authorized evaluation

First establish the unchanged snapshot's behavior, since historical results
cannot substitute for that baseline. Assess each option separately before
combining them. The consensus option should establish the final-inlier
contract, even if it reduces recall; recovery should demonstrate that extra
proposals yield geometrically correct poses; triangulation should demonstrate
longer-lived support rather than just a larger landmark count. A regression in
one mechanism must remain attributable to that mechanism.

If recovery still has no usable 3D support through novel room views, an atlas
becomes the relevant next design question. Increasing the search budget cannot
create observations of landmarks that were never mapped. No new experiment,
budget extension, or runtime action was started as part of this proposal.

## Additional five-minute review

The source-only follow-up preserved the private pose solver's original call
shape when consensus revalidation is disabled, and added primary/fallback
phase labels to recovery diagnostics. It also documented the stochastic-search
and multiple-hypothesis limitations above. These changes remain unexecuted.
The project quota gate returned `CONSERVE` with 10% weekly allowance remaining;
no additional consultant was launched, and no independent-review approval is
claimed. Candidate hashes and the patch were refreshed after the edits.

A second follow-up added the staged implementation plan and required reciprocal
current-keyframe observation membership when selecting older covisible views.
Source inspection also found a scale-sensitive denominator floor in the existing
triangulation angle calculation. The plan includes its algebraic counterexample
and a separate correction/verification task; the shared triangulation routine
has not been changed and no historical failure is attributed to that finding.
