"""The diagnostic perturbation hook is inert by default and applies exactly once."""
import numpy as np

import local_bundle


def test_hook_inert_by_default_and_applies_once(monkeypatch):
    poses = {0: np.eye(4), 3: np.eye(4), 7: np.eye(4)}
    monkeypatch.setattr(local_bundle, "_diagnostic_perturbation_applied", False)
    monkeypatch.setattr(local_bundle, "DIAGNOSTIC_FIRST_BA_TRANSLATION_PERTURBATION_M", None)
    local_bundle._apply_diagnostic_perturbation(poses)
    assert all(np.array_equal(p, np.eye(4)) for p in poses.values())
    monkeypatch.setattr(local_bundle, "DIAGNOSTIC_FIRST_BA_TRANSLATION_PERTURBATION_M", 1e-9)
    local_bundle._apply_diagnostic_perturbation(poses)
    assert poses[7][0, 3] == 1e-9 and poses[3][0, 3] == 0 and poses[0][0, 3] == 0
    local_bundle._apply_diagnostic_perturbation(poses)
    assert poses[7][0, 3] == 1e-9
