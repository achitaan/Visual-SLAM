# Component-ablation harness (A / M / B / C)

The protocol is `results/component-ablation-20261022/PROTOCOL.md`, owned by the parent. The run
list is `schedule.json`, also parent-owned. This harness only reads those two files.

| `--component-mode` | Arm | SharedSlam construction |
|---|---|---|
| `vo` | A, matched VO | `persistent_map=False`, `bundle_enabled=False`, `loop_mode='off'` |
| `map_nobundle` | M, diagnostic | `bundle_enabled=False`, `loop_mode='off'` |
| `local_ba` | B, local SLAM | `bundle_enabled=True`, `loop_mode='off'` |
| `live` | C, full live | `bundle_enabled=True`, `loop_mode='live'` |

Apart from `persistent_map`, `bundle_enabled` and `loop_mode`, every MappingConfig and
PerformanceConfig field keeps the evaluator default. A test enforces this. No arm uses prefetch,
image export or the feature cache.

## Arm A: matched stereo VO

Arm A is `SharedSlam._process_frame_vo` in `src/shared_slam.py`. It uses the same frontend code
as the other arms:

- `_prepare_frame_images`
- `_extract`, with the same SIFT settings, SGBM disparity and stereo depth policy
- `_physical_stereo_reference_inputs`
- the profiled `estimate_stereo_reference` call, with the same constant-motion prior and the
  same `min_inliers`

The pose of frame k is `pose(source) @ measurement`. The source is the last accepted frame. Arm A
never runs map tracking, keyframe or landmark maintenance, BA, the loop worker or the pose graph.
The map object only stores the trajectory.

Failure handling follows the persistent path and uses the same labels:

- **Initialization:** the same stereo test as the persistent path (at least 30 unique supported
  rows covering at least 4 cells).
- **Failed reference:** the previous pose is held and the frame is labelled `lost`.
- **Retry window:** the source frame is retried while `index - source <= 3`. A success after a
  loss is labelled `relocalized`.
- **Chain restart:** arm A has no map, so it cannot relocalize geometrically. Once the gap
  exceeds 3 frames, the first frame that passes the initialization test restarts the chain at the
  held pose. That frame is labelled `relocalized` with `pose_source=vo_chain_restart`.

## Evidence recorded per run

### Contract counters

Each run records these counters in `run.json` under `contract`:

- `_track`, `_keyframe` and `_relocalize` calls
- calls to the actual BA solver
- loop jobs submitted
- loop worker threads started
- loop matching and verification calls
- graph solves
- stereo reference queries: attempted, valid and reverse-verified

The evaluator checks these counters against the mode's contract. A violation sets the status to
`contract_violation`.

### Timers

- **Exclusive timers:** each stretch of main-thread time is assigned to exactly one stage: the
  innermost instrumented stage running at that moment. The stages do not overlap and their sum
  stays within the process wall time.
- **`process_frame_residual`:** time spent inside `process()` while no finer stage was running.
  It mixes several kinds of work, so it is not a subsystem.
- **Background loop thread:** this thread has its own exclusive timers and CPU time. They are
  never added to wall time.
- **Inclusive timers:** the existing StageProfile timers are reported too, labelled inclusive,
  because they overlap.

### Arm C trajectories and loop log

Arm C writes these trajectories:

| File | Contents |
|---|---|
| `trajectory-online.txt` | the pose each `process()` call returned |
| `trajectory-pre-close.txt` | the map trajectory, captured immediately before `close()` |
| `trajectory-final.txt` | the trajectory after `close()` |
| `trajectory-post-drain-pre-sweep.txt` | the trajectory between the drain and a new sweep; written only when `close()` submitted a new snapshot |

The loop log records for each job:

- frame endpoints and map revisions
- submit, solve and apply timestamps
- whether it was applied during input or at shutdown
- for jobs applied at shutdown, `shutdown_classification`: `preexisting_job_drain` or
  `new_final_sweep`

The production scheduling policy is unchanged. The harness only observes it through pass-through
instance wrappers.

### Reference poses

Reference poses are loaded through `ReferenceGate`. The gate opens only after `close()` and the
compact export have finished.

## Runner

`scripts/component_ablation_run.py` drives the runs.

- **`--plan`:** checks the schedule's orders, rotations, sequence reversal and that each block has
  one M run, then prints the exact commands in the recorded order.
- **`--next N`:** runs the next N unrecorded entries, one at a time.
- **`--stage0-smoke`:** runs 12 frames of 04 per arm. These runs go under `stage0/`, are labelled
  `benchmark: false` and are excluded from benchmark results.

Before every run the runner checks free physical disk space again. The required free space is
1.5 GiB plus 100 MiB, with a 2 GiB campaign logical cap. These limits can be raised but never
lowered. When a run has to wait, the exact free bytes go to `runs/admission-log.json`.

Run status goes to `runs/ledger.json`. Run IDs are never reused, and failed or incomplete runs
stay recorded.
