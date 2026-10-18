"""Bounded, detached local BA jobs; only the submitting thread may commit.

The synchronous solver remains the acceptance oracle. Its private MapState is
disposable: solving never retains an authoritative object or invokes a callback.
Snapshots include the complete geometry read set because held-out observations
and independent motion guards can reach outside the optimized local window.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import get_ident
from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from kitti import validate_pose
from local_bundle import local_bundle_adjustment
from slam_state import Landmark, MapState, MappingKeyframe, Observation


@dataclass(frozen=True)
class SnapshotLimits:
    max_bytes: int = 64 * 1024 * 1024
    max_keyframes: int = 10_000
    max_landmarks: int = 100_000
    max_observations: int = 1_000_000
    max_frames: int = 100_000
    max_features: int = 1_000_000
    max_motion_edges: int = 200_000


@dataclass(frozen=True)
class FrozenArray:
    """Bytes-backed arrays cannot be made writable, unlike setflags(False)."""

    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def array(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)


class _Budget:
    def __init__(self, maximum: int):
        self.maximum = maximum
        self.used = 0

    def charge(self, count: int) -> None:
        self.used += count
        if self.used > self.maximum:
            raise ValueError("bundle_snapshot_byte_limit")

    def array(self, value: Any) -> FrozenArray:
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            raise ValueError("bundle_snapshot_requires_real_numeric_arrays")
        # Account conservatively for record/tuple overhead as well as payload.
        self.charge(array.nbytes + 256)
        return FrozenArray(array.dtype.str, tuple(array.shape), array.tobytes())


@dataclass(frozen=True)
class BundleSnapshot:
    owner: int
    state_identity: int
    created_at: float
    revision: int
    geometry_revision: int
    metric: bool
    matrix: FrozenArray
    baseline: float
    disparity_offset: float
    options: tuple[tuple[str, Any], ...]
    # keyframe: id, frame, pose, pixels, landmark IDs, image size
    keyframes: tuple
    # landmark: id, anchor, position, (keyframe ID, pixel, right_u) observations
    landmarks: tuple
    # frame: pose, anchor, relative pose, status
    frames: tuple
    motion: tuple
    snapshot_bytes: int
    snapshot_seconds: float
    snapshot_lock_seconds: float


@dataclass(frozen=True)
class BundleCandidate:
    snapshot: BundleSnapshot
    keyframe_poses: tuple
    landmark_positions: tuple
    report: dict
    solve_seconds: float
    queue_seconds: float


def _options(options: dict) -> tuple:
    allowed = {"window", "max_landmarks", "optimized", "solver_accuracy",
               "selection_policy", "jacobian_mode", "profile_solver", "max_residual_rows", "linear_solver"}
    defaults = {"gauge_mode": "veto", "landmark_policy": "bounded_fixed",
                "retain_source_observations": False}
    result = {}
    for key, value in options.items():
        if key in defaults and value == defaults[key]:
            continue
        if key not in allowed or not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"Unsupported background bundle option: {key}")
        result[key] = value
    return tuple(result.items())


def prepare_bundle(state: MapState, matrix: np.ndarray, baseline: float = 0.0,
                   *, disparity_offset: float = 0.0,
                   limits: SnapshotLimits | None = None, **options) -> BundleSnapshot:
    """Copy the bounded read set while locked; fail before queuing oversized work."""
    started = perf_counter()
    limits = limits or SnapshotLimits()
    for value in vars(limits).values():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError("Snapshot limits must be positive integers")
    solver_options = _options(options)
    if not np.isfinite([baseline, disparity_offset]).all():
        raise ValueError("Bundle calibration must be finite")
    budget = _Budget(limits.max_bytes)
    calibration = np.asarray(matrix)
    if calibration.shape != (3, 3) or not np.isfinite(calibration).all():
        raise ValueError("Bundle calibration must be a finite 3x3 matrix")
    frozen_matrix = budget.array(calibration)
    with state.lock:
        lock_started = perf_counter()
        counts = (len(state.keyframes), len(state.landmarks), len(state.poses),
                  len(state.stereo_motion))
        caps = (limits.max_keyframes, limits.max_landmarks, limits.max_frames,
                limits.max_motion_edges)
        if any(count > cap for count, cap in zip(counts, caps)):
            raise ValueError("bundle_snapshot_geometry_limit")
        if state.retained_source_observations:
            raise ValueError("Background bundle does not support retained observations")
        if not (len(state.poses) == len(state.pose_anchors)
                == len(state.relative_poses) == len(state.statuses)):
            raise ValueError("Inconsistent bundle frame history")
        observations = sum(len(item.observations) for item in state.landmarks.values())
        features = sum(len(item.pixels) for item in state.keyframes.values())
        if observations > limits.max_observations or features > limits.max_features:
            raise ValueError("bundle_snapshot_observation_limit")
        budget.charge(512 * sum(counts) + 256 * observations)
        keyframes = tuple(
            (key, item.frame, budget.array(item.pose), budget.array(item.pixels),
             budget.array(item.landmark_ids),
             None if item.image_size is None else tuple(item.image_size))
            for key, item in state.keyframes.items())
        landmarks = tuple(
            (key, item.anchor, budget.array(item.position), tuple(
                (camera, budget.array(obs.pixel),
                 None if obs.right_u is None else float(obs.right_u))
                for camera, obs in item.observations.items()))
            for key, item in state.landmarks.items())
        frames = tuple(
            (budget.array(pose), anchor, budget.array(relative), str(status))
            for pose, anchor, relative, status in zip(
                state.poses, state.pose_anchors, state.relative_poses, state.statuses))
        motion = tuple((tuple(edge), budget.array(value))
                       for edge, value in state.stereo_motion.items())
        revision, geometry_revision, metric = state.revision, state.geometry_revision, state.metric
        lock_seconds = perf_counter() - lock_started
    return BundleSnapshot(get_ident(), id(state), started, revision, geometry_revision, bool(metric),
                          frozen_matrix, float(baseline), float(disparity_offset), solver_options,
                          keyframes, landmarks, frames, motion, budget.used,
                          perf_counter() - started, lock_seconds)


def _detached_state(snapshot: BundleSnapshot) -> MapState:
    state = MapState(metric=snapshot.metric)
    state.revision, state.geometry_revision = snapshot.revision, snapshot.geometry_revision
    for key, frame, pose, pixels, ids, image_size in snapshot.keyframes:
        state.keyframes[key] = MappingKeyframe(
            key, frame, pose.array().copy(), pixels.array(), np.empty((0, 0)),
            ids.array(), image_size=image_size)
    for key, anchor, position, observations in snapshot.landmarks:
        state.landmarks[key] = Landmark(
            key, position.array().copy(), np.empty(0), anchor,
            {camera: Observation(pixel.array(), right_u)
             for camera, pixel, right_u in observations})
    for pose, anchor, relative, status in snapshot.frames:
        state.poses.append(pose.array().copy())
        state.pose_anchors.append(anchor)
        state.relative_poses.append(relative.array().copy())
        state.statuses.append(status)
    state.stereo_motion = {edge: value.array() for edge, value in snapshot.motion}
    return state


def solve_bundle(snapshot: BundleSnapshot, *, queued_at: float | None = None) -> BundleCandidate:
    """Run the unchanged acceptance logic against private state, never the live map."""
    started = perf_counter()
    state = _detached_state(snapshot)
    report = local_bundle_adjustment(
        state, snapshot.matrix.array(), snapshot.baseline,
        disparity_offset=snapshot.disparity_offset, **dict(snapshot.options))
    accepted = report.get("applied") is True
    # Candidate sizes cannot exceed the corresponding snapshot geometry.
    budget = _Budget(snapshot.snapshot_bytes)
    poses = tuple((key, budget.array(item.pose)) for key, item in state.keyframes.items()) if accepted else ()
    points = tuple((key, budget.array(item.position)) for key, item in state.landmarks.items()) if accepted else ()
    return BundleCandidate(snapshot, poses, points, {**report, "applied": False,
                           "candidate_accepted": accepted}, perf_counter() - started,
                           0.0 if queued_at is None else max(0.0, started - queued_at))


def _equal(value: Any, frozen: FrozenArray) -> bool:
    return np.array_equal(value, frozen.array(), equal_nan=True)


def _conflict(state: MapState, snapshot: BundleSnapshot, matrix: np.ndarray,
              baseline: float, disparity_offset: float) -> str | None:
    if id(state) != snapshot.state_identity:
        return "wrong_map"
    if (state.revision != snapshot.revision
            or state.geometry_revision != snapshot.geometry_revision):
        return "stale_revision"
    if (bool(state.metric) != snapshot.metric or not _equal(matrix, snapshot.matrix)
            or baseline != snapshot.baseline or disparity_offset != snapshot.disparity_offset):
        return "stale_calibration"
    if (tuple(state.keyframes) != tuple(row[0] for row in snapshot.keyframes)
            or tuple(state.landmarks) != tuple(row[0] for row in snapshot.landmarks)):
        return "stale_membership"
    if state.retained_source_observations:
        return "unsupported_retained_observations"
    for key, frame, pose, pixels, ids, image_size in snapshot.keyframes:
        live = state.keyframes[key]
        if (live.id != key or live.frame != frame or not _equal(live.pose, pose)
                or not _equal(live.pixels, pixels) or not _equal(live.landmark_ids, ids)
                or (None if live.image_size is None else tuple(live.image_size)) != image_size):
            return "stale_keyframe"
    for key, anchor, position, observations in snapshot.landmarks:
        live = state.landmarks[key]
        if (live.id != key or live.anchor != anchor or not _equal(live.position, position)
                or tuple(live.observations) != tuple(row[0] for row in observations)):
            return "stale_landmark"
        for camera, pixel, right_u in observations:
            observation = live.observations[camera]
            if not _equal(observation.pixel, pixel) or observation.right_u != right_u:
                return "stale_observation"
    if not (len(state.poses) == len(state.pose_anchors) == len(state.relative_poses)
            == len(state.statuses) >= len(snapshot.frames)):
        return "stale_frame_history"
    for index, (pose, anchor, relative, status) in enumerate(snapshot.frames):
        if (state.pose_anchors[index] != anchor or state.statuses[index] != status
                or not _equal(state.poses[index], pose)
                or not _equal(state.relative_poses[index], relative)):
            return "stale_frame_history"
    for edge, measurement in snapshot.motion:
        if edge not in state.stereo_motion or not _equal(state.stereo_motion[edge], measurement):
            return "stale_motion_evidence"
    return None


def _validate_commit(state: MapState, corrected: dict, points: dict) -> dict:
    """Validate all writes and all newly appended motion guards before any mutation."""
    if set(corrected) != set(state.keyframes) or set(points) != set(state.landmarks):
        raise ValueError("Incomplete bundle candidate")
    for pose in corrected.values():
        if np.iscomplexobj(pose) or pose.dtype.kind not in "biuf":
            raise ValueError("Bundle poses must be real numeric arrays")
        validate_pose(pose)
    if 0 not in corrected or not np.allclose(corrected[0], state.keyframes[0].pose, atol=1e-8):
        raise ValueError("Origin must remain fixed")
    for point in points.values():
        if (point.shape != (3,) or np.iscomplexobj(point)
                or point.dtype.kind not in "biuf" or not np.isfinite(point).all()):
            raise ValueError("Invalid bundle landmark")
    corrections = {key: (np.eye(4) if np.array_equal(pose, state.keyframes[key].pose)
                         else pose @ np.linalg.inv(state.keyframes[key].pose))
                   for key, pose in corrected.items()}
    updated = []
    for pose, anchor, relative in zip(state.poses, state.pose_anchors, state.relative_poses):
        validate_pose(pose)
        validate_pose(relative)
        if anchor is not None and anchor not in corrected:
            raise ValueError("Unknown frame anchor")
        candidate_pose = pose if anchor is None else corrections[anchor] @ pose
        validate_pose(candidate_pose)
        updated.append(candidate_pose)
    if not state.metric:
        # apply_corrections multiplies monocular depths in place, even at scale 1.
        # Reject malformed/read-only storage before it can cause a partial write.
        for frame in state.keyframes.values():
            depth = frame.depth_points
            if depth is not None and (not isinstance(depth, np.ndarray)
                    or not depth.flags.writeable or depth.dtype.kind not in "fc"):
                raise ValueError("Invalid mutable monocular depth storage")
    translation_errors, rotation_errors = [], []
    for (first, second), measurement in state.stereo_motion.items():
        if not 0 <= first < second < len(updated):
            raise ValueError("Invalid stereo motion endpoints")
        validate_pose(measurement)
        first_anchor, second_anchor = state.pose_anchors[first], state.pose_anchors[second]
        # The same left SE3 action preserves relative motion exactly. Other
        # edges, including evidence appended while solving, need the full guard.
        if first_anchor == second_anchor:
            continue
        first_correction = np.eye(4) if first_anchor is None else corrections[first_anchor]
        second_correction = np.eye(4) if second_anchor is None else corrections[second_anchor]
        if np.array_equal(first_correction, second_correction):
            continue
        difference = np.linalg.inv(measurement) @ np.linalg.inv(updated[first]) @ updated[second]
        translation_errors.append(float(np.linalg.norm(difference[:3, 3])))
        rotation_errors.append(float(np.degrees(Rotation.from_matrix(difference[:3, :3]).magnitude())))
    diagnostics = {
        "commit_motion_checks": len(translation_errors),
        "commit_max_motion_translation_error_m": max(translation_errors, default=0.0),
        "commit_max_motion_rotation_error_deg": max(rotation_errors, default=0.0),
    }
    if any(value > .5 for value in translation_errors) or any(value > 1.5 for value in rotation_errors):
        raise ValueError("independent_stereo_motion_inconsistency")
    return diagnostics


def commit_bundle(state: MapState, candidate: BundleCandidate, matrix: np.ndarray,
                  baseline: float = 0.0, *, disparity_offset: float = 0.0) -> dict:
    """Atomically accept an unchanged read set, allowing appended non-keyframes."""
    snapshot = candidate.snapshot
    if get_ident() != snapshot.owner:
        raise RuntimeError("Bundle commit must run on the snapshot owner thread")
    report = {**candidate.report, "applied": False, "snapshot_bundle": True,
              "background_bundle": False,
              "snapshot_bytes": snapshot.snapshot_bytes,
              "snapshot_seconds": snapshot.snapshot_seconds,
              "snapshot_lock_seconds": snapshot.snapshot_lock_seconds,
              "solve_seconds": candidate.solve_seconds,
              "queue_seconds": candidate.queue_seconds,
              "correction_age_seconds": perf_counter() - snapshot.created_at,
              "commit_lock_seconds": 0.0, "discarded": False}
    if not candidate.report.get("candidate_accepted"):
        return report
    with state.lock:
        started = perf_counter()
        try:
            reason = _conflict(state, snapshot, matrix, baseline, disparity_offset)
            if reason is not None:
                report.update(reason=reason, discarded=True)
                return report
            corrected = {key: pose.array() for key, pose in candidate.keyframe_poses}
            points = {key: position.array() for key, position in candidate.landmark_positions}
            report.update(_validate_commit(state, corrected, points))
            applied = state.apply_corrections(snapshot.revision, corrected,
                                              propagate_landmarks=False, landmark_updates=points)
            report.update(applied=bool(applied), discarded=not applied)
            if not applied:
                report["reason"] = "atomic_apply_rejected"
            return report
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, np.linalg.LinAlgError) as error:
            report.update(reason="commit_validation_failed", discarded=True,
                          error_type=type(error).__name__, error=str(error))
            return report
        finally:
            report["commit_lock_seconds"] = perf_counter() - started


class BundleWorker:
    """One running job, no pending queue, explicit owner-thread drain or discard."""

    def __init__(self, *, limits: SnapshotLimits | None = None):
        self.owner = get_ident()
        self.limits = limits or SnapshotLimits()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-bundle")
        self._future: Future | None = None
        self._snapshot: BundleSnapshot | None = None
        self._closed = False
        self.submitted = self.discarded = self.work_errors = self.busy_skips = 0

    def _check_owner(self) -> None:
        if get_ident() != self.owner:
            raise RuntimeError("Bundle worker must be used by its owner thread")

    @property
    def pending(self) -> bool:
        return self._future is not None

    def submit(self, state: MapState, matrix: np.ndarray, baseline: float = 0.0,
               *, disparity_offset: float = 0.0, **options) -> bool:
        self._check_owner()
        if self._closed:
            raise RuntimeError("Bundle worker is closed")
        if self.pending:
            self.busy_skips += 1
            return False
        snapshot = prepare_bundle(state, matrix, baseline, disparity_offset=disparity_offset,
                                  limits=self.limits, **options)
        self._snapshot = snapshot
        self._future = self._executor.submit(solve_bundle, snapshot, queued_at=perf_counter())
        self.submitted += 1
        return True

    def poll(self, state: MapState, matrix: np.ndarray, baseline: float = 0.0,
             *, disparity_offset: float = 0.0) -> dict | None:
        self._check_owner()
        if self._future is None or not self._future.done():
            return None
        return self.drain(state, matrix, baseline, disparity_offset=disparity_offset)

    def drain(self, state: MapState, matrix: np.ndarray, baseline: float = 0.0,
              *, disparity_offset: float = 0.0) -> dict | None:
        self._check_owner()
        if self._future is None:
            return None
        future, snapshot = self._future, self._snapshot
        try:
            candidate = future.result()
            report = commit_bundle(state, candidate, matrix, baseline, disparity_offset=disparity_offset)
            report["background_bundle"] = True
            self.discarded += int(report.get("discarded", False))
            return report
        except Exception as error:
            self.work_errors += 1
            self.discarded += 1
            return {"applied": False, "background_bundle": True, "discarded": True,
                    "reason": "bundle_worker_error", "error_type": type(error).__name__,
                    "error": str(error), "correction_age_seconds": perf_counter() - snapshot.created_at}
        finally:
            self._future = self._snapshot = None

    def cancel(self) -> dict | None:
        """Join running private work and discard it; cancellation never commits."""
        self._check_owner()
        if self._future is None:
            return None
        future = self._future
        future.cancel()
        error = None
        if not future.cancelled():
            try:
                future.result()
            except Exception as caught:
                error = caught
                self.work_errors += 1
        self._future = self._snapshot = None
        self.discarded += 1
        return {"applied": False, "background_bundle": True, "discarded": True,
                "reason": "bundle_cancelled", "error_type": None if error is None else type(error).__name__}

    def close(self, *, finish: bool = False, state: MapState | None = None,
              matrix: np.ndarray | None = None, baseline: float = 0.0,
              disparity_offset: float = 0.0) -> dict | None:
        self._check_owner()
        if finish and (state is None or matrix is None):
            raise ValueError("Finishing a bundle worker requires state and calibration")
        try:
            return (self.drain(state, matrix, baseline, disparity_offset=disparity_offset)
                    if finish else self.cancel())
        finally:
            self._closed = True
            self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        self._check_owner()
        return self

    def __exit__(self, *_):
        self.close()
