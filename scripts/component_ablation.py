"""Component-ablation harness core: matched VO (A), map/no-BA (M), local BA (B), live (C).

Harness only. Production estimator, mapping and loop-scheduling policy are not
changed; this module selects an existing configuration per arm, observes the
existing call paths through pass-through counters/timers, records loop
scheduling evidence and evaluates trajectories only after estimator shutdown.

Timer semantics (documented in every run record):

* ``exclusive_main_thread_s``: each interval of the main thread is attributed
  to exactly one stage, the innermost instrumented stage active at that
  moment, measured directly from monotonic push/pop timestamps. The stages are
  disjoint by construction and their sum cannot exceed the main-thread wall.
  ``process_frame_residual`` is time inside ``SharedSlam.process`` while no finer
  stage was active (pose selection, bookkeeping, pruning); it is a measured
  residual of mixed content, not a subsystem.
* ``exclusive_worker_threads_s``: the same attribution on background loop
  threads. It overlaps the main thread and is never added to wall time.
* ``inclusive_profile``: the existing StageProfile nested timers, labelled
  inclusive; they overlap and must not be summed as percentages.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
_SRC = _SCRIPTS.parent / "src"
for _path in (str(_SRC), str(_SCRIPTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared_slam import MappingConfig, SharedSlam  # noqa: E402
from stage_profile import StageProfile  # noqa: E402
from performance import PerformanceConfig  # noqa: E402

now = time.perf_counter

MODES = {
    "vo": {"arm": "A", "persistent_map": False, "bundle_enabled": False, "loop_mode": "off",
           "label": "matched stereo VO: frame-to-frame verified stereo reference only"},
    "map_nobundle": {"arm": "M", "persistent_map": True, "bundle_enabled": False, "loop_mode": "off",
                     "label": "diagnostic: persistent map and map tracking, no BA, no loops"},
    "local_ba": {"arm": "B", "persistent_map": True, "bundle_enabled": True, "loop_mode": "off",
                 "label": "local SLAM: persistent map, local BA, no loops"},
    "live": {"arm": "C", "persistent_map": True, "bundle_enabled": True, "loop_mode": "live",
             "label": "full live SLAM: persistent map, local BA, live loops and pose graph"},
}
ARM_TO_MODE = {spec["arm"]: mode for mode, spec in MODES.items()}
# The only MappingConfig fields allowed to differ between arms.
ARM_VARIABLE_CONFIG_FIELDS = ("bundle_enabled", "loop_mode")

# Existing StageProfile names -> disjoint component stages.
STAGE_OF = {
    "_extract": "frontend_extraction",
    "matching": "descriptor_matching",
    "verified_reference_retry_matching": "descriptor_matching",
    "stereo_reference": "stereo_verification",
    "_keyframe_stereo_reference": "stereo_verification",
    "stereo_depth_verification": "stereo_verification",
    "stereo_map_depth_verification": "stereo_verification",
    "_track": "map_tracking_maintenance",
    "_keyframe": "map_tracking_maintenance",
    "_relocalize": "map_tracking_maintenance",
    "local_bundle": "local_ba",
    "bundle_boundary_wait": "local_ba",
    "background_loops": "loop_retrieval",
    "loop_retrieval_index": "loop_retrieval",
    "loop_matching": "loop_retrieval",
    "loop_verification": "loop_verification",
    "graph_optimization": "pose_graph_solve",
}
HARNESS_STAGES = ("image_loading", "process_frame_residual", "loop_snapshot_schedule",
                  "loop_poll_and_wait", "correction_application", "estimator_shutdown_residual",
                  "compact_export", "frontend_stereo_row_selection")
# Unprofiled SharedSlam helpers observed by pass-through instance wrappers.
HARNESS_METHOD_STAGES = {
    "_physical_stereo_reference_inputs": "stereo_verification",
    "_unique_supported_feature_rows": "frontend_stereo_row_selection",
}


def mapping_config(mode, *, features=1500, stereo_depth_policy="supported"):
    """Default configuration; only bundle/loop switches differ between arms."""
    spec = MODES[mode]
    return MappingConfig(features=features, stereo_depth_policy=stereo_depth_policy,
                         bundle_enabled=spec["bundle_enabled"], loop_mode=spec["loop_mode"])


def performance_config():
    """The evaluator's default performance configuration (no prefetch, CPU matching)."""
    return PerformanceConfig(retrieval="current", matching_backend="cpu",
                             cpu_optimizations=True, profile=False)


class ExclusiveClock:
    """Per-thread innermost-stage attribution with directly measured intervals."""

    def __init__(self, clock=now):
        self.clock = clock
        self.main_thread = threading.get_ident()
        self._local = threading.local()
        self._lock = threading.Lock()
        self.exclusive = {"main": defaultdict(float), "worker": defaultdict(float)}
        self.entries = {"main": Counter(), "worker": Counter()}

    def _state(self):
        state = getattr(self._local, "state", None)
        if state is None:
            state = self._local.state = {"stack": [], "last": None}
        return state

    def _role(self):
        return "main" if threading.get_ident() == self.main_thread else "worker"

    def push(self, stage):
        state, current = self._state(), self.clock()
        role = self._role()
        with self._lock:
            if state["stack"]:
                self.exclusive[role][state["stack"][-1]] += current - state["last"]
            self.entries[role][stage] += 1
        state["stack"].append(stage)
        state["last"] = current

    def pop(self):
        state, current = self._state(), self.clock()
        stage = state["stack"].pop()
        with self._lock:
            self.exclusive[self._role()][stage] += current - state["last"]
        state["last"] = current

    @contextlib.contextmanager
    def stage(self, name):
        self.push(name)
        try:
            yield
        finally:
            self.pop()

    def report(self):
        with self._lock:
            return {role: {stage: float(value) for stage, value in sorted(values.items())}
                    for role, values in self.exclusive.items()}


class ComponentStageProfile(StageProfile):
    """StageProfile that also feeds the exclusive clock and stereo query counters."""

    def __init__(self, clock, **kwargs):
        super().__init__(**kwargs)
        self.component_clock = clock
        self.stereo_queries = Counter()

    @contextlib.contextmanager
    def measure(self, name):
        with self.component_clock.stage(STAGE_OF.get(name, "other_profiled")):
            with super().measure(name):
                yield

    def call(self, name, function, *args, **kwargs):
        result = super().call(name, function, *args, **kwargs)
        if name == "stereo_reference":
            self.stereo_queries["attempted"] += 1
            if result is not None:
                self.stereo_queries["valid"] += 1
                if result.get("reverse_checked"):
                    self.stereo_queries["reverse_verified"] += 1
        return result

    def calls(self, name):
        with self.lock:
            return int(self.values[name][0]) if name in self.values else 0


def _copy_poses(state):
    with state.lock:
        return [np.array(pose, dtype=float, copy=True) for pose in state.poses]


class ComponentInstrumentation:
    """Pass-through counters, timers and loop-job evidence for one SharedSlam."""

    def __init__(self, clock=None):
        self.clock = clock or ExclusiveClock()
        self.profile = ComponentStageProfile(self.clock)
        self.phase = "setup"
        self.counters = Counter()
        self.jobs = []
        self.applications = []
        self.shutdown_polls = []
        self.last_input_frame = None
        self.slam = None
        self._job_lock = threading.Lock()
        self._future_jobs = {}

    def build_slam(self, matrix, camera, mode, *, features=1500, stereo_depth_policy="supported"):
        spec = MODES[mode]
        slam = SharedSlam(matrix, stereo=camera,
                          config=mapping_config(mode, features=features,
                                                stereo_depth_policy=stereo_depth_policy),
                          performance=performance_config(),
                          persistent_map=spec["persistent_map"], profile=self.profile)
        self.attach(slam)
        return slam

    def _staged(self, stage, function):
        clock = self.clock

        def staged(*args, **kwargs):
            with clock.stage(stage):
                return function(*args, **kwargs)

        return staged

    def attach(self, slam):
        if slam.profile is not self.profile:
            raise ValueError("SharedSlam must be constructed with this instrumentation profile")
        self.slam = slam
        clock, counters = self.clock, self.counters

        original_run_bundle = slam._run_bundle

        def run_bundle(*args, **kwargs):
            counters["ba_solver_calls"] += 1
            return original_run_bundle(*args, **kwargs)

        slam._run_bundle = run_bundle
        original_process = slam.process

        def process(*args, **kwargs):
            with clock.stage("process_frame_residual"):
                return original_process(*args, **kwargs)

        slam.process = process
        # Unprofiled per-frame helpers with a clear component: attribute them
        # directly instead of leaving them in the residual.
        for name, stage in HARNESS_METHOD_STAGES.items():
            setattr(slam, name, self._staged(stage, getattr(slam, name)))
        worker, state = slam.loop_worker, slam.map
        original_schedule, original_poll = worker.schedule, worker.poll
        original_solve = worker._solve
        original_apply = state.apply_snapshot_corrections

        def schedule(target):
            with clock.stage("loop_snapshot_schedule"):
                counters["loop_schedule_calls"] += 1
                with self._job_lock:
                    before = worker.future
                    requested = now()
                    result = original_schedule(target)
                    after = worker.future
                    if after is not None and after is not before:
                        job = {
                            "job": len(self.jobs),
                            "submitted_phase": self.phase,
                            "kind": "new_final_sweep" if self.phase == "shutdown" else "live_job",
                            "requested_monotonic": requested,
                            "submitted_monotonic": now(),
                            "after_input_frame": self.last_input_frame,
                            "map_revision_at_submit": int(target.revision),
                            "keyframes_at_submit": len(target.keyframes),
                            "snapshot_latest_keyframe": worker.last_scheduled_keyframe,
                            "outcome": "pending",
                        }
                        self.jobs.append(job)
                        self._future_jobs[id(after)] = (after, job)
                        counters["loop_jobs_submitted"] += 1
                return result

        def solve(keyframes, revision, loops, force=False, pending_pairs=None):
            with self._job_lock:  # waits until schedule() has registered this job
                job = self.jobs[-1] if self.jobs else {"job": None}
            started, cpu = now(), time.thread_time()
            try:
                result = original_solve(keyframes, revision, loops, force, pending_pairs)
            except Exception as error:
                job["solve_error"] = type(error).__name__
                raise
            finally:
                job["solve_start_monotonic"] = started
                job["solve_end_monotonic"] = now()
                job["worker_thread_cpu_s"] = time.thread_time() - cpu
            frames = {int(i): int(k.frame) for i, k in keyframes.items()}
            job["snapshot_revision"] = int(revision)
            job["forced"] = bool(force)
            job["proposed"] = [
                {"first_keyframe": int(a["first_keyframe"]), "second_keyframe": int(a["second_keyframe"]),
                 "first_frame": frames.get(int(a["first_keyframe"])),
                 "second_frame": frames.get(int(a["second_keyframe"])),
                 "appearance_matches": int(a["appearance_matches"]),
                 "verified": bool(a["geometrically_verified"])}
                for a in result.get("attempts", [])
            ]
            job["newly_verified"] = [[int(i), int(j)] for i, j in result.get("new_loops", [])]
            job["graph_solve_invoked"] = result.get("correction") is not None
            return result

        def poll(target, wait=False):
            with clock.stage("loop_poll_and_wait"):
                future = worker.future
                entry = self._future_jobs.get(id(future)) if future is not None else None
                job = entry[1] if entry is not None and entry[0] is future else None
                events_before = len(worker.events)
                started = now()
                applied = original_poll(target, wait)
                finished = now()
                consumed = future is not None and worker.future is not future
                if consumed and job is not None:
                    events = worker.events[events_before:]
                    kinds = {event.get("type") for event in events}
                    job.update(
                        consumed_monotonic=finished,
                        consumed_phase=self.phase,
                        poll_wait=bool(wait),
                        poll_seconds=finished - started,
                        outcome=("applied" if applied else "failed" if "loop_failed" in kinds
                                 else "discarded_stale_revision" if "loop_discarded" in kinds
                                 else "no_correction"),
                        applied_during=("input" if self.phase == "input" else "shutdown")
                        if applied else None,
                    )
                    if applied:
                        job["apply_monotonic"] = self.applications[-1]["end_monotonic"] \
                            if self.applications else finished
                        job["map_revision_after_apply"] = int(target.revision)
                    if self.phase == "shutdown":
                        job["shutdown_classification"] = (
                            "new_final_sweep" if job["submitted_phase"] == "shutdown"
                            else "preexisting_job_drain")
                if self.phase == "shutdown":
                    self.shutdown_polls.append({
                        "job": None if job is None else job["job"],
                        "consumed": bool(consumed),
                        "applied": bool(applied),
                        "wait": bool(wait),
                        "monotonic": finished,
                        "poses": _copy_poses(target),
                    })
                return applied

        def apply_snapshot_corrections(*args, **kwargs):
            with clock.stage("correction_application"):
                started = now()
                accepted = original_apply(*args, **kwargs)
                finished = now()
            self.applications.append({"start_monotonic": started, "end_monotonic": finished,
                                      "accepted": bool(accepted), "phase": self.phase,
                                      "map_revision_after": int(state.revision)})
            return accepted

        worker.schedule = schedule
        worker.poll = poll
        worker._solve = solve
        state.apply_snapshot_corrections = apply_snapshot_corrections
        return slam

    # ------------------------------------------------------------------ evidence
    def contract(self, mode, slam):
        """Counters proving which subsystems ran, and contract violations."""
        profile, worker = self.profile, slam.loop_worker
        keyframe_frames = sorted(int(k.frame) for k in slam.map.keyframes.values())
        counters = {
            "persistent_map": bool(getattr(slam, "persistent_map", True)),
            "frontend_extract_calls": profile.calls("_extract"),
            "descriptor_matching_calls": profile.calls("matching"),
            "stereo_reference_attempted": int(profile.stereo_queries["attempted"]),
            "stereo_reference_valid": int(profile.stereo_queries["valid"]),
            "stereo_reference_reverse_verified": int(profile.stereo_queries["reverse_verified"]),
            "map_tracking_calls": profile.calls("_track"),
            "relocalization_calls": profile.calls("_relocalize"),
            "keyframe_stereo_reference_calls": profile.calls("_keyframe_stereo_reference"),
            "keyframe_insertions": profile.calls("_keyframe"),
            "keyframes_in_map": len(slam.map.keyframes),
            "keyframe_frame_span": (keyframe_frames[-1] - keyframe_frames[0]) if keyframe_frames else 0,
            "landmarks_in_map": len(slam.map.landmarks),
            "local_bundle_blocks_entered": profile.calls("local_bundle"),
            "ba_solver_calls": int(self.counters["ba_solver_calls"]),
            "ba_applied": int(sum(bool(r.get("applied")) for r in slam.bundle_reports)),
            "loop_worker_mode": worker.mode,
            "loop_schedule_calls": int(self.counters["loop_schedule_calls"]),
            "loop_jobs_submitted": int(self.counters["loop_jobs_submitted"]),
            "loop_worker_threads_started": len(getattr(worker.executor, "_threads", ())),
            "loop_retrieval_matching_calls": profile.calls("loop_matching"),
            "loop_verification_calls": profile.calls("loop_verification"),
            "loop_pairs_verified": int(sum(p["verified"] for j in self.jobs for p in j.get("proposed", []))),
            "pose_graph_solves": profile.calls("graph_optimization"),
            "loop_corrections_applied": int(sum(j.get("outcome") == "applied" for j in self.jobs)),
            "verified_loops_retained": len(worker.verified),
        }
        violations = []

        def require(condition, message):
            if not condition:
                violations.append(message)

        spec = MODES[mode]
        require(counters["persistent_map"] == spec["persistent_map"], "persistent_map mismatch")
        require(worker.mode == spec["loop_mode"], "loop worker mode mismatch")
        require(slam.config.bundle_enabled == spec["bundle_enabled"], "bundle switch mismatch")
        if mode != "live":
            for key in ("loop_jobs_submitted", "loop_worker_threads_started",
                        "loop_retrieval_matching_calls", "loop_verification_calls", "pose_graph_solves"):
                require(counters[key] == 0, f"{key} must be zero in {mode}")
        if mode == "vo":
            for key in ("map_tracking_calls", "relocalization_calls", "keyframe_stereo_reference_calls",
                        "keyframe_insertions", "keyframes_in_map", "landmarks_in_map",
                        "local_bundle_blocks_entered", "ba_solver_calls"):
                require(counters[key] == 0, f"{key} must be zero in vo")
        if mode == "map_nobundle":
            require(counters["ba_solver_calls"] == 0, "ba_solver_calls must be zero in map_nobundle")
            require(counters["keyframe_insertions"] > 0
                    or not any(s in ("tracking", "relocalized") for s in slam.map.statuses),
                    "map_nobundle must insert keyframes once tracking starts")
        if mode in ("local_ba", "live") and counters["keyframes_in_map"] >= 3:
            require(counters["ba_solver_calls"] > 0, "BA must run once three keyframes exist")
        if mode == "live":
            eligible = counters["keyframes_in_map"] >= 3 and counters["keyframe_frame_span"] >= 150
            if eligible:
                require(counters["loop_jobs_submitted"] > 0, "live loop worker must be scheduled")
                require(counters["loop_worker_threads_started"] >= 1, "live loop worker thread must start")
            solved_jobs = sum(bool(j.get("graph_solve_invoked")) for j in self.jobs)
            require(counters["pose_graph_solves"] == solved_jobs,
                    "graph solve count must equal jobs reporting a solve")
            for job in self.jobs:
                if job.get("newly_verified"):
                    require(job.get("graph_solve_invoked") is True,
                            f"job {job['job']} verified a loop without a graph solve")
        if mode == "live":
            if counters["loop_corrections_applied"]:
                loop_status = "verified_loop_correction_applied"
            elif counters["loop_pairs_verified"]:
                loop_status = "verified_loops_without_applied_correction"
            else:
                loop_status = "no_verified_loop_not_a_demonstrated_correction"
        else:
            loop_status = "loops_disabled"
        return {"counters": counters, "violations": violations, "contract_ok": not violations,
                "live_loop_status": loop_status}

    def loop_log(self, reference):
        """Compact job log; monotonic stamps relative to ``reference``."""
        rows = []
        for job in self.jobs:
            row = {}
            for key, value in job.items():
                row[key] = (value - reference) if key.endswith("_monotonic") and value is not None else value
            rows.append(row)
        return rows


class ReferenceGate:
    """Reference poses become readable only after estimator shutdown."""

    def __init__(self, loader):
        self._loader = loader
        self.released_monotonic = None
        self.reads = []

    def release(self):
        self.released_monotonic = now()

    def load(self, *args, **kwargs):
        if self.released_monotonic is None:
            raise RuntimeError("reference poses requested before estimator shutdown")
        self.reads.append(now())
        return self._loader(*args, **kwargs)


def _percentiles(values):
    if not len(values):
        return {}
    return dict(zip(("p50", "p95", "p99"),
                    (float(v) * 1000 for v in np.percentile(values, [50, 95, 99]))))


def _save_poses(path, poses):
    from kitti import save_poses_txt
    if poses:
        save_poses_txt(path, poses)
    else:
        Path(path).write_text("", encoding="ascii")


def _trajectory_hash(poses):
    digest = hashlib.sha256()
    for pose in poses:
        digest.update(np.asarray(pose, np.float64).tobytes())
    return digest.hexdigest()


def peak_memory_bytes():
    try:
        from evaluate_shared_slam import peak_memory_mb
        return int(peak_memory_mb() * 1024**2)
    except Exception:  # pragma: no cover - platform specific
        return None


def _gpu_usage(metadata):
    """GPU memory is reported only when CUDA matching actually ran."""
    cuda_calls = int(metadata.get("cuda_calls", 0) or 0) if isinstance(metadata, dict) else 0
    if cuda_calls <= 0:
        return {"used": False}
    return {"used": True, "cuda_calls": cuda_calls,
            "peak_cuda_allocated_mb": metadata.get("peak_cuda_allocated_mb")}


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")


def _status_summary(statuses):
    states = Counter(statuses)
    intervals, start = [], None
    for i, status in enumerate([*statuses, "end"]):
        if status == "lost" and start is None:
            start = i
        elif status != "lost" and start is not None:
            intervals.append({"first_frame": start, "last_frame": i - 1,
                              "recovered": status in ("tracking", "relocalized")})
            start = None
    return {
        "states": dict(states),
        "lost_frames": int(states["lost"]),
        "initializing_frames": int(states["initializing"]),
        "relocalized_frames": int(states["relocalized"]),
        "initialization_frame": next((i for i, s in enumerate(statuses) if s == "tracking"), None),
        "lost_intervals": intervals,
    }


def evaluate_trajectories(truth, trajectories, statuses):
    """Rigid SE(3) and unaligned ATE plus KITTI segment errors per trajectory."""
    from metrics import evaluate_trajectory
    result = {}
    for label, poses in trajectories.items():
        if poses is None:
            continue
        try:
            metrics = evaluate_trajectory(truth[: len(poses)], poses, "se3")
            metrics = {k: v for k, v in metrics.items() if k != "segments"}
            metrics["unaligned_ate_rmse_m"] = metrics["raw_ate_rmse_m"]
        except ValueError as error:
            metrics = {"evaluation_error": str(error)}
        result[label] = metrics
    result["tracking"] = _status_summary(list(statuses))
    return result


def execute(slam, instr, *, mode, frame_count, load_frame, output, timeline, run_meta,
            reference_gate=None, reference_count=None, sparse_points=2000):
    """Run one arm to completion and write compact outputs.

    ``timeline`` holds monotonic stamps already taken by the caller
    (``script_start``, ``imports_done``, ``setup_done``, ``input_ready``).
    Reference poses are read through ``reference_gate`` only after the
    estimator is closed and the compact export is written.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    origin = timeline["script_start"]
    emitted, online, tracking_latency, service_latency = [], [], [], []
    statuses, sources, inliers = [], [], []
    interruption = None
    instr.phase = "input"
    clock = instr.clock
    for index in range(frame_count):
        frame_started = now()
        try:
            with clock.stage("image_loading"):
                left, right = load_frame(index)
        except (OSError, ValueError) as error:
            interruption = {"reason": "input_error", "frame": index, "error_type": type(error).__name__}
            break
        tracking_started = now()
        pose, info = slam.process(index, left, right)
        published = now()
        instr.last_input_frame = index
        online.append(np.array(pose, dtype=float, copy=True))
        emitted.append(published - origin)
        tracking_latency.append(published - tracking_started)
        service_latency.append(published - frame_started)
        statuses.append(info.get("state"))
        sources.append(info.get("pose_source"))
        inliers.append(int(info.get("num_inliers", 0) or 0))
    timeline["last_input_processed"] = now()
    pre_close = _copy_poses(slam.map)
    instr.phase = "shutdown"
    with clock.stage("estimator_shutdown_residual"):
        slam.close(finish=interruption is None)
    timeline["worker_drain_done"] = now()
    instr.phase = "closed"
    final = _copy_poses(slam.map)
    post_drain = None
    sweep_jobs = [job for job in instr.jobs if job["submitted_phase"] == "shutdown"]
    drain_polls = [p for p in instr.shutdown_polls if p["consumed"] or p["wait"]]
    if sweep_jobs and drain_polls:
        # Map after draining jobs submitted during input, before any new final sweep.
        sweep_ids = {job["job"] for job in sweep_jobs}
        before_sweep = [p for p in instr.shutdown_polls if p["job"] not in sweep_ids]
        post_drain = before_sweep[-1]["poses"] if before_sweep else pre_close
    with clock.stage("compact_export"):
        _save_poses(output / "trajectory-online.txt", online)
        _save_poses(output / "trajectory-pre-close.txt", pre_close)
        _save_poses(output / "trajectory-final.txt", final)
        if post_drain is not None:
            _save_poses(output / "trajectory-post-drain-pre-sweep.txt", post_drain)
        points = np.asarray(slam.map_points_sample(sparse_points), np.float32).reshape(-1, 3)
        np.save(output / "sparse-sample.npy", points)
        write_json(output / "frames.json", {
            "emitted_seconds_since_script_start": emitted,
            "tracking_seconds": tracking_latency,
            "service_seconds": service_latency,
            "status": statuses, "pose_source": sources, "num_inliers": inliers,
        })
    timeline["final_export_done"] = now()
    contract = instr.contract(mode, slam)
    processed = len(slam.map.poses)
    applications = [{**a, "start_monotonic": a["start_monotonic"] - origin,
                     "end_monotonic": a["end_monotonic"] - origin} for a in instr.applications]
    shutdown_applied = [job["job"] for job in instr.jobs if job.get("applied_during") == "shutdown"]
    record = {
        "schema": "component_ablation_run_v1",
        **run_meta,
        "component_mode": mode,
        "arm": MODES[mode]["arm"],
        "arm_label": MODES[mode]["label"],
        "configuration": dict(slam.config.__dict__),
        "persistent_map": bool(getattr(slam, "persistent_map", True)),
        "performance_configuration": dict(slam.performance.__dict__),
        "matching_backend": slam.matcher.metadata(),
        "frames_requested": frame_count,
        "frames_processed": processed,
        "interruption": interruption,
        "contract": contract,
        "loop_log": instr.loop_log(origin),
        "correction_applications": applications,
        "shutdown": {
            "final_only_sweep_submitted": bool(sweep_jobs),
            "final_only_sweep_jobs": [job["job"] for job in sweep_jobs],
            "jobs_applied_at_shutdown": shutdown_applied,
            "pre_close_equals_final": bool(len(pre_close) == len(final) and all(
                np.array_equal(a, b) for a, b in zip(pre_close, final))),
            "trajectory_sha256": {"online": _trajectory_hash(online), "pre_close": _trajectory_hash(pre_close),
                                   "final": _trajectory_hash(final),
                                   **({"post_drain_pre_sweep": _trajectory_hash(post_drain)}
                                      if post_drain is not None else {})},
        },
        "trajectory_definitions": {
            "online": "pose returned by each process call, before later or shutdown corrections",
            "pre_close": "map trajectory after the final input, captured immediately before close()",
            "post_drain_pre_sweep": "after draining jobs submitted during input, before a new final sweep (written only when a sweep was submitted)",
            "final": "map trajectory after close() drained workers",
        },
        "latency_ms": {"tracking": _percentiles(tracking_latency), "service": _percentiles(service_latency)},
        "timer_semantics": __doc__.split("Timer semantics")[1].strip(),
        "exclusive_main_thread_s": None,
        "exclusive_worker_threads_s": None,
        "worker_thread_cpu_s": float(sum(job.get("worker_thread_cpu_s", 0.0) for job in instr.jobs)),
        "inclusive_profile": {"label": "INCLUSIVE nested timers; overlapping; not additive",
                              "stages": slam.profile.report(), "counters": dict(slam.profile.counters)},
        "peak_process_memory_bytes": peak_memory_bytes(),
        "gpu": _gpu_usage(slam.matcher.metadata()),
        "sparse_sample_points": int(len(points)),
    }
    # Accuracy: reference poses are released only now, after shutdown and export.
    evaluation = {"schema": "component_ablation_evaluation_v1", "run_id": run_meta.get("run_id"),
                  "component_mode": mode, "arm": MODES[mode]["arm"],
                  "ground_truth_used_for_estimation": False}
    if reference_gate is not None:
        reference_gate.release()
        timeline["reference_released"] = reference_gate.released_monotonic
        try:
            truth = reference_gate.load()
            available = len(truth)
            evaluation["reference_poses_available"] = available
            evaluation["coverage"] = ("full" if processed == available and interruption is None
                                      else "partial")
            if processed <= available:
                evaluation.update(evaluate_trajectories(
                    truth, {"online": online, "pre_close": pre_close, "final": final,
                            **({"post_drain_pre_sweep": post_drain} if post_drain is not None else {})},
                    slam.map.statuses))
            else:
                evaluation["evaluation_error"] = "more estimates than reference poses"
        except (OSError, ValueError) as error:
            evaluation["evaluation_error"] = str(error)
        evaluation["reference_read_after_shutdown"] = all(
            read >= timeline["worker_drain_done"] for read in reference_gate.reads)
    else:
        evaluation["tracking"] = _status_summary(list(slam.map.statuses))
        evaluation["coverage"] = "unevaluated"
    if reference_count is not None:
        evaluation["expected_frames"] = reference_count
    status = ("interrupted_" + interruption["reason"] if interruption
              else "contract_violation" if not contract["contract_ok"]
              else "initialization_failed" if not any(s in ("tracking", "relocalized") for s in statuses)
              else "completed_with_tracking_loss" if "lost" in statuses else "completed")
    record["status"] = evaluation["status"] = status
    timeline["exit"] = now()
    exclusive = clock.report()
    record["exclusive_main_thread_s"] = exclusive["main"]
    record["exclusive_worker_threads_s"] = exclusive["worker"]
    main_sum = float(sum(exclusive["main"].values()))
    record["timeline_s_since_script_start"] = {k: v - origin for k, v in timeline.items()}
    wall = timeline["exit"] - origin
    record["process_wall_s"] = wall
    record["exclusive_main_thread_sum_s"] = main_sum
    record["exclusive_sum_within_wall"] = bool(main_sum <= wall + 1e-9)
    input_window = timeline["last_input_processed"] - timeline["input_ready"]
    record["processing_fps"] = (processed / input_window) if input_window > 0 else None
    record["cost_per_frame_ms"] = (1000 * wall / processed) if processed else None
    write_json(output / "run.json", record)
    write_json(output / "evaluation.json", evaluation)
    return record, evaluation
