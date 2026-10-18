"""The diagnostic perturbation hook is inert by default and is consumed only on commit."""
import numpy as np

import local_bundle


def test_hook_inert_by_default_and_consumed_only_after_successful_apply(monkeypatch):
    monkeypatch.setattr(local_bundle, "_diagnostic_perturbation_applied", False)
    monkeypatch.setattr(local_bundle, "DIAGNOSTIC_FIRST_BA_TRANSLATION_PERTURBATION_M", None)
    poses = {0: np.eye(4), 3: np.eye(4), 7: np.eye(4)}
    assert local_bundle._apply_diagnostic_perturbation(poses) is None
    assert all(np.array_equal(p, np.eye(4)) for p in poses.values())

    monkeypatch.setattr(local_bundle, "DIAGNOSTIC_FIRST_BA_TRANSLATION_PERTURBATION_M", 1e-9)
    target = local_bundle._apply_diagnostic_perturbation(poses)
    assert target == 7 and poses[7][0, 3] == 1e-9 and poses[0][0, 3] == 0
    local_bundle._commit_diagnostic_perturbation(target, applied=False)
    assert local_bundle._diagnostic_perturbation_applied is False  # rejected commit keeps one-shot

    fresh = {0: np.eye(4), 5: np.eye(4)}
    target = local_bundle._apply_diagnostic_perturbation(fresh)
    local_bundle._commit_diagnostic_perturbation(target, applied=True)
    assert local_bundle._diagnostic_perturbation_applied is True
    later = {0: np.eye(4), 9: np.eye(4)}
    assert local_bundle._apply_diagnostic_perturbation(later) is None
    assert np.array_equal(later[9], np.eye(4))
