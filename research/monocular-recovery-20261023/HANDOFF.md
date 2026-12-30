# Monocular recovery: review handoff

**Status: isolated, unexecuted candidate.** Prepared for the existing OpenCode
owner; not sent or queued. No active implementation file has been edited. Tests,
imports, benchmarks, and SLAM runs remain deferred under the user's instruction.

## Read in this order

1. [Research report](README.md): observed failures, source findings, primary
   sources, assumptions, and limitations.
2. [Implementation plan](IMPLEMENTATION_PLAN.md): stages, prerequisites,
   acceptance evidence, paired comparisons, and architecture decision points.
3. [Manifest](manifest.json): exact baseline/candidate hashes and artifact inventory.
4. [Candidate patch](candidate.patch): changes against the recorded baseline.

The baseline Git revision identifies context; the file hashes identify the exact
starting content. Check both before integration. `base/` and `candidate/` contain
complete source copies; candidate/ is an overlay, not a standalone application.

## What this package proposes

| Switch | Change | Main uncertainty |
|---|---|---|
| `--monocular-refined-consensus` | Recheck final PnP inliers and permit one additional refinement after pruning | May reduce tracking recall; no executed compatibility or geometry evidence |
| `--monocular-recovery-fallback` | Rank distinct live 3D pools, honor input support floors, and try a bounded fallback | Extra false-recovery opportunities and map-lock latency |
| `--monocular-covisible-triangulation` | Preserve recent references and add bounded older observation-linked views | Older pose drift and an unresolved scale-sensitive triangulation primitive |

All switches default to false and reject stereo use. Numeric thresholds are
unchanged, but pruning/refitting can change acceptance in either direction;
the consensus option is not guaranteed to accept a subset of previous poses.
The recovery ranker honors `max(20, config.min_inliers)` input matches;
the existing recovery pose solver still requires 20 inliers. These are different
gates. Reciprocal observation membership and live landmark identity determine
which older views can be proposed; triangulation still decides admissible points.

## First review packet

Reconcile the patch with the current implementation. Review consensus revalidation
first, then recovery selection and rollback, then older-reference mapping. Keep
each mechanism independently selectable. Do not assume the historical run and
the receiving source are equivalent. Do not rewrite existing transaction or
physical-observation fixes that the candidate already uses.

Pay particular attention to:

- Whether returned consensus IDs satisfy the pixel/depth gates at the returned
  pose, with the original input denominator and unchanged support thresholds.
- Whether distinct-pool ranking matches the descriptor-only tracking inputs,
  including a configured input floor above 20 and physical-pixel deduplication.
- Whether probes preserve the initial miss/track state on failure and exceptions,
  and commit only the selected winner.
- Whether diagnostics distinguish a pool passing prerequisites from passing
  geometry, and passing geometry from being selected.
- Whether older-reference selection preserves both sides of observation
  membership and the original temporal references and ownership checks.

The triangulation angle denominator counterexample in the plan is a separate
numerical prerequisite. It does not establish the historical cause. Do not
promote the older-reference option while that prerequisite is unresolved.

## Read the new recovery diagnostics literally

| Outcome | Meaning |
|---|---|
| `recovered` | The existing geometric verifier selected a pose; physical correctness still needs evaluation |
| `empty_map` | No eligible keyframes exist |
| `no_viable_3d_pool` | No distinct pool passed the matching count/coverage prerequisites |
| `geometry_rejected_all_probed_pools` | Every tried pool failed verification, with no viable fallback pool left unprobed in this search |
| `probe_budget_exhausted` | Verification failed and viable fallback pools remain beyond that pass's cap |

There are at most five probes per pass, ten per recovery call. A short primary
list does not transfer unused slots to the fallback pass. Counts named
`primary_viable_keyframes` and `fallback_viable_keyframes` count representatives
of distinct landmark pools, not geometric successes. Per-attempt `phase`,
`geometry_passed`, and `selected` retain those distinctions.

## What can be claimed now

The archived independent room run lost tracking for 790 consecutive frames while
map revision remained fixed. At frame 250 during that loss, there were 1,435
detected features but only three matches to the map. This supports investigating map connectivity;
it does not prove which candidate will improve it. The archived version ranked
all keyframes before its top-five geometric probes, so current approximate
retrieval omission cannot explain that historical run.

The candidate has received manual source review and artifact hash checks only.
There is no measured accuracy, runtime, test-pass, or independent-review claim.
Changing a flag back to false does not repair a map already built with it; later
comparisons must start with fresh map state. Preserve original run artifacts and
revert only owned changes if integration is rejected, never unrelated work.

The next executable work is the plan's correctness stage, only after the user
lifts the no-execution constraint. This handoff does not trigger that work.
