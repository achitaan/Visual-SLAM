"""Application handoff lifecycle, separate from the worker's numerical tests."""
from types import SimpleNamespace

import numpy as np
import pytest

import shared_slam
from shared_slam import MappingConfig, SharedSlam
from stage_profile import StageProfile


def application(worker):
    slam = SharedSlam.__new__(SharedSlam)
    slam.bundle_worker = worker
    slam._pending_bundle_frame = 7
    slam._pending_bundle_kwargs = {"solver_accuracy": "precise"}
    slam.bundle_reports = []
    slam.map = object()
    slam.K = np.eye(3)
    slam.stereo = None
    slam.profile = StageProfile()
    slam.loop_worker = SimpleNamespace(close=lambda *args, **kwargs: None)
    return slam


def test_discarded_job_recomputes_required_mapping_on_owner(monkeypatch):
    calls = []
    worker = SimpleNamespace(pending=True, drain=lambda *a, **k: {
        "applied": False, "discarded": True, "reason": "stale_revision"})
    slam = application(worker)
    def solve(*args, **kwargs):
        calls.append((args, kwargs))
        return {"applied": True}
    monkeypatch.setattr(shared_slam, "local_bundle_adjustment", solve)
    slam._drain_bundle()
    # The lifecycle contract requires one replacement solve, never silent loss.
    assert len(calls) == 1 and calls[0][0][0] is slam.map
    assert calls[0][1] == {"solver_accuracy": "precise"}
    assert slam.bundle_reports[-1]["recomputed_after"] == "stale_revision"
    assert slam.bundle_reports[-1]["frame"] == 7
    assert slam._pending_bundle_frame is None


@pytest.mark.parametrize("finish", [True, False])
def test_shutdown_drains_only_for_successful_completion(finish):
    events = []
    worker = SimpleNamespace(pending=True,
        drain=lambda *a, **k: events.append("drain") or {"applied": True},
        close=lambda **k: events.append(("close", k)))
    slam = application(worker)
    slam.close(finish=finish)
    # Cancelled runs join/discard private work; completed runs commit then join.
    assert events == (["drain"] if finish else []) + [("close", {"finish": False})]


def test_shutdown_closes_both_workers_when_required_retry_raises(monkeypatch):
    events = []
    worker = SimpleNamespace(pending=True,
        drain=lambda *a, **k: {"applied": False, "discarded": True, "reason": "worker_error"},
        close=lambda **k: events.append("bundle_closed"))
    slam = application(worker)
    slam.loop_worker = SimpleNamespace(close=lambda *a, **k: events.append("loop_closed"))
    def failed_retry(*a, **k):
        raise RuntimeError("replacement solve failed")
    monkeypatch.setattr(shared_slam, "local_bundle_adjustment", failed_retry)
    with pytest.raises(RuntimeError, match="replacement solve failed"):
        slam.close()
    assert events == ["bundle_closed", "loop_closed"]


@pytest.mark.parametrize("change", [
    {"bundle_jacobian": "bad"}, {"bundle_selection": "bad"},
    {"bundle_max_residual_rows": 0}, {"bundle_max_residual_rows": True},
    {"bundle_execution": "background"},
    {"bundle_execution": "snapshot", "loop_mode": "off", "bundle_enabled": False},
    {"bundle_selection": "connected", "bundle_landmark_policy": "joint_tracks"},
])
def test_invalid_experimental_configuration_fails_before_processing(change):
    with pytest.raises(ValueError):
        MappingConfig(**change)
