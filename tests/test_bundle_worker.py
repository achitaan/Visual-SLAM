"""Worker isolation, conflict detection and owner-thread commit contracts."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

import bundle_worker as worker_module
from bundle_worker import (BundleCandidate, BundleWorker, FrozenArray, SnapshotLimits,
                           commit_bundle, prepare_bundle, solve_bundle)
from local_bundle import local_bundle_adjustment
from mapping_geometry import project
from slam_state import MapState, MappingKeyframe, Observation


MATRIX = np.array([[250., 0., 320.], [0., 250., 240.], [0., 0., 1.]])


def _pose(x):
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


def _state(*, metric=True):
    state = MapState(metric=metric)
    world = np.random.default_rng(22).uniform([-2., -2., 5.], [2., 2., 12.], (24, 3))
    for key, x in enumerate([0., .5, 1.]):
        pixels, _ = project(world, _pose(x), MATRIX)
        estimate = _pose(x + (.1 if key == 2 else 0.))
        state.keyframes[key] = MappingKeyframe(
            key, key, estimate, pixels, np.ones((24, 128)), np.arange(24),
            image=np.ones((8, 8), dtype=np.uint8))
        state.record(estimate, "tracking", key)
    for point in world:
        observations = {}
        for key, x in enumerate([0., .5, 1.]):
            pixel, depth = project(point[None], _pose(x), MATRIX)
            observations[key] = Observation(pixel[0], float(pixel[0, 0] - 250 * .2 / depth[0]))
        state.add_landmark(point, np.ones(128), 2, observations)
    return state


def _frozen(value):
    value = np.asarray(value)
    return FrozenArray(value.dtype.str, value.shape, value.tobytes())


def _candidate(state, *, shift=-.1):
    """Manufactured rigid camera update isolates commit logic from optimization."""
    snapshot = prepare_bundle(state, MATRIX, .2)
    poses = []
    for key, item in state.keyframes.items():
        pose = item.pose.copy()
        if key == 2:
            pose[0, 3] += shift
        poses.append((key, _frozen(pose)))
    return BundleCandidate(snapshot, tuple(poses), tuple(
        (key, _frozen(item.position)) for key, item in state.landmarks.items()),
        {"applied": False, "candidate_accepted": True}, 0., 0.)


def test_detached_solve_matches_synchronous_and_preserves_live_inputs():
    state, reference = _state(), _state()
    snapshot = prepare_bundle(state, MATRIX, .2, window=3, max_landmarks=20)
    original_pose = state.keyframes[2].pose.copy()
    candidate = solve_bundle(snapshot)
    expected = local_bundle_adjustment(reference, MATRIX, .2, window=3, max_landmarks=20)
    assert expected["applied"] and candidate.report["candidate_accepted"]
    assert not candidate.report["applied"]
    assert state.revision == 0 and np.array_equal(state.keyframes[2].pose, original_pose)
    report = commit_bundle(state, candidate, MATRIX, .2)
    assert report["applied"]
    # The synchronous solver is the frozen behavioral reference for this wrapper.
    for key in reference.keyframes:
        np.testing.assert_allclose(state.keyframes[key].pose, reference.keyframes[key].pose, atol=1e-12)
    for key in reference.landmarks:
        np.testing.assert_allclose(state.landmarks[key].position, reference.landmarks[key].position, atol=1e-12)


def test_snapshot_immutable_and_excludes_images_descriptors():
    state = _state()
    snapshot = prepare_bundle(state, MATRIX, .2)
    old = snapshot.keyframes[0][3].array().copy()
    state.keyframes[0].pixels[:] = 17
    assert np.array_equal(snapshot.keyframes[0][3].array(), old)
    with pytest.raises(ValueError):
        snapshot.keyframes[0][3].array().setflags(write=True)
    detached = worker_module._detached_state(snapshot)
    assert detached.keyframes[0].image is None
    assert detached.keyframes[0].descriptors.size == detached.landmarks[0].descriptor.size == 0
    assert not np.shares_memory(detached.keyframes[0].pose, state.keyframes[0].pose)


@pytest.mark.parametrize("mutation,reason", [
    (lambda state: state.keyframes.pop(1), "stale_membership"),
    (lambda state: state.keyframes.update({3: state.keyframes[2]}), "stale_membership"),
    (lambda state: state.landmarks.pop(0), "stale_membership"),
    (lambda state: state.add_landmark(np.array([0., 0., 5.]), np.zeros(128), 0, {}), "stale_membership"),
    (lambda state: state.landmarks[0].position.__setitem__(0, 99.), "stale_landmark"),
    (lambda state: state.landmarks[0].observations[0].pixel.__setitem__(0, 99.), "stale_observation"),
    (lambda state: setattr(state.landmarks[0].observations[0], "right_u", 99.), "stale_observation"),
    (lambda state: state.landmarks[0].observations.pop(0), "stale_landmark"),
    (lambda state: state.keyframes[1].pose.__setitem__((0, 3), 99.), "stale_keyframe"),
    (lambda state: state.keyframes[0].landmark_ids.__setitem__(0, 99), "stale_keyframe"),
    (lambda state: setattr(state, "revision", state.revision + 1), "stale_revision"),
    (lambda state: setattr(state, "geometry_revision", state.geometry_revision + 1), "stale_revision"),
    (lambda state: state.poses[0].__setitem__((0, 3), 99.), "stale_frame_history"),
])
def test_conflicting_mutation_discards_without_a_write(mutation, reason):
    state = _state()
    candidate = _candidate(state)
    mutation(state)
    before = {key: value.position.copy() for key, value in state.landmarks.items()}
    revision = state.revision
    report = commit_bundle(state, candidate, MATRIX, .2)
    assert not report["applied"] and report["reason"] == reason and report["discarded"]
    assert state.revision == revision
    assert report["commit_lock_seconds"] > 0
    for key, position in before.items():
        assert np.array_equal(state.landmarks[key].position, position)


def test_loop_correction_invalidates_candidate():
    state = _state()
    candidate = _candidate(state)
    corrected = {key: item.pose.copy() for key, item in state.keyframes.items()}
    corrected[1][0, 3] += .01
    assert state.apply_corrections(0, corrected)
    assert commit_bundle(state, candidate, MATRIX, .2)["reason"] == "stale_revision"


def test_candidate_cannot_commit_to_an_equivalent_different_map():
    state, other = _state(), _state()
    candidate = _candidate(state)
    report = commit_bundle(other, candidate, MATRIX, .2)
    assert report["reason"] == "wrong_map" and other.revision == 0


@pytest.mark.parametrize("field", ["matrix", "baseline", "disparity_offset"])
def test_calibration_changes_discard(field):
    state = _state()
    candidate = _candidate(state)
    args = dict(matrix=MATRIX.copy(), baseline=.2, disparity_offset=0.)
    if field == "matrix":
        args[field][0, 0] += 1.
    else:
        args[field] += .1
    assert commit_bundle(state, candidate, **args)["reason"] == "stale_calibration"


def test_append_only_frames_propagate_without_mutating_emitted_pose():
    state = _state()
    candidate = _candidate(state)
    state.record(_pose(1.3), "tracking", 2)
    emitted = state.poses[-1]
    state.add_stereo_motion(2, 3, _pose(.2))
    state.add_stereo_motion(1, 3, _pose(.8))
    report = commit_bundle(state, candidate, MATRIX, .2)
    assert report["applied"] and report["commit_motion_checks"] == 1
    # Both poses anchored at keyframe 2 receive the manufactured -0.1m shift.
    assert state.poses[-1][0, 3] == pytest.approx(1.2)
    assert emitted[0, 3] == 1.3
    np.testing.assert_allclose(state.relative_poses[-1], _pose(.2), atol=1e-12)


def test_new_cross_anchor_motion_is_rechecked_and_can_veto():
    state = _state()
    candidate = _candidate(state, shift=-.6)
    state.record(_pose(1.3), "tracking", 2)
    state.add_stereo_motion(1, 3, _pose(.8))
    report = commit_bundle(state, candidate, MATRIX, .2)
    assert not report["applied"] and report["error"] == "independent_stereo_motion_inconsistency"
    assert state.revision == 0 and state.poses[-1][0, 3] == 1.3


def test_existing_motion_evidence_cannot_change_or_disappear():
    state = _state()
    state.add_stereo_motion(0, 1, _pose(.5))
    candidate = _candidate(state)
    state.stereo_motion[(0, 1)][0, 3] += .1
    assert commit_bundle(state, candidate, MATRIX, .2)["reason"] == "stale_motion_evidence"
    state.stereo_motion.clear()
    assert commit_bundle(state, candidate, MATRIX, .2)["reason"] == "stale_motion_evidence"


@pytest.mark.parametrize("malformation", ["point", "pose", "missing", "history", "depth"])
def test_invalid_candidate_or_append_cannot_partially_write(malformation):
    state = _state(metric=malformation != "depth")
    candidate = _candidate(state)
    if malformation == "point":
        candidate = replace(candidate, landmark_positions=((0, _frozen([np.nan, 0., 1.])),)
                            + candidate.landmark_positions[1:])
    elif malformation == "pose":
        candidate = replace(candidate, keyframe_poses=candidate.keyframe_poses[:-1]
                            + ((2, _frozen(np.zeros((4, 4)))),))
    elif malformation == "missing":
        candidate = replace(candidate, landmark_positions=candidate.landmark_positions[:-1])
    elif malformation == "history":
        state.record(_pose(1.3), "tracking", 2)
        state.pose_anchors[-1] = 99
    else:
        state.keyframes[1].depth_points = np.ones((3, 3), dtype=int)
    before = {key: item.position.copy() for key, item in state.landmarks.items()}
    report = commit_bundle(state, candidate, MATRIX, .2)
    assert not report["applied"] and report["reason"] == "commit_validation_failed"
    assert state.revision == state.geometry_revision == 0
    assert state.keyframes[2].pose[0, 3] == 1.1
    for key, value in before.items():
        assert np.array_equal(value, state.landmarks[key].position)


@pytest.mark.parametrize("limits", [SnapshotLimits(max_bytes=1024),
                                    SnapshotLimits(max_landmarks=1),
                                    SnapshotLimits(max_observations=1),
                                    SnapshotLimits(max_features=1)])
def test_oversized_snapshot_rejected_before_submission(limits):
    with BundleWorker(limits=limits) as worker:
        with pytest.raises(ValueError, match="bundle_snapshot"):
            worker.submit(_state(), MATRIX, .2)
        assert not worker.pending and worker.submitted == 0


@pytest.mark.parametrize("options", [{"training_factor_provider": lambda _: None},
                                      {"diagnostic_sink": lambda *_: None},
                                      {"landmark_policy": "joint_tracks"},
                                      {"gauge_mode": "canonical_two_bridge"},
                                      {"retain_source_observations": True}])
def test_unsupported_stateful_solver_contracts_rejected(options):
    with pytest.raises(ValueError, match="Unsupported"):
        prepare_bundle(_state(), MATRIX, .2, **options)


def test_owner_thread_required_for_commit_and_worker_access():
    state = _state()
    candidate = _candidate(state)
    with BundleWorker() as worker, ThreadPoolExecutor(max_workers=1) as other:
        with pytest.raises(RuntimeError, match="owner"):
            other.submit(commit_bundle, state, candidate, MATRIX, .2).result()
        with pytest.raises(RuntimeError, match="owner"):
            other.submit(worker.submit, state, MATRIX, .2).result()
    assert state.revision == 0


def test_single_inflight_poll_drain_and_reuse(monkeypatch):
    state = _state()
    candidate = _candidate(state)
    entered, release = Event(), Event()

    def solve(snapshot, **_):
        entered.set()
        assert release.wait(5)
        return replace(candidate, snapshot=snapshot)

    monkeypatch.setattr(worker_module, "solve_bundle", solve)
    with BundleWorker() as worker:
        assert worker.submit(state, MATRIX, .2)
        try:
            assert entered.wait(5)
            assert worker.poll(state, MATRIX, .2) is None
            assert not worker.submit(state, MATRIX, .2)
            assert worker.submitted == worker.busy_skips == 1
        finally:
            release.set()
        assert worker.drain(state, MATRIX, .2)["applied"]
        assert not worker.pending
        assert worker.submit(state, MATRIX, .2)
        worker.cancel()
        assert not worker.pending


def test_worker_error_is_observable_and_next_job_can_run(monkeypatch):
    def failed(*_, **__):
        raise ArithmeticError("forced solver failure")

    monkeypatch.setattr(worker_module, "solve_bundle", failed)
    state = _state()
    with BundleWorker() as worker:
        worker.submit(state, MATRIX, .2)
        report = worker.drain(state, MATRIX, .2)
        assert report["reason"] == "bundle_worker_error"
        assert report["error_type"] == "ArithmeticError"
        assert worker.work_errors == worker.discarded == 1 and not worker.pending
        assert worker.submit(state, MATRIX, .2)
    assert state.revision == 0


def test_close_joins_running_job_without_committing(monkeypatch):
    state = _state()
    candidate = _candidate(state)
    entered, release, finished = Event(), Event(), Event()

    def solve(snapshot, **_):
        entered.set()
        assert release.wait(5)
        finished.set()
        return replace(candidate, snapshot=snapshot)

    monkeypatch.setattr(worker_module, "solve_bundle", solve)
    worker = BundleWorker()
    worker.submit(state, MATRIX, .2)
    assert entered.wait(5)
    release.set()
    report = worker.close(finish=False)
    assert finished.is_set() and report["reason"] == "bundle_cancelled"
    assert state.revision == 0 and not worker.pending
    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(state, MATRIX, .2)
    worker.close()


def test_rejected_solve_never_appears_applied():
    state = MapState()
    candidate = solve_bundle(prepare_bundle(state, MATRIX))
    report = commit_bundle(state, candidate, MATRIX)
    assert not report["applied"] and not report["candidate_accepted"]
    assert report["reason"] == "insufficient_keyframes"


def test_explicit_finish_commits_and_releases_executor(monkeypatch):
    state = _state()
    candidate = _candidate(state)
    monkeypatch.setattr(worker_module, "solve_bundle",
                        lambda snapshot, **_: replace(candidate, snapshot=snapshot))
    worker = BundleWorker()
    worker.submit(state, MATRIX, .2)
    report = worker.close(finish=True, state=state, matrix=MATRIX, baseline=.2)
    assert report["applied"] and state.revision == 1 and not worker.pending
    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(state, MATRIX, .2)
