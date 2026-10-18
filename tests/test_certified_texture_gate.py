"""Certified texture gate: identical decisions to the original float32 np.std."""
import numpy as np
import pytest

import stereo_depth as sd
from performance import PerformanceConfig
from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates


def _patch(std, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 1, (11, 11))
    values = (values - values.mean()) / values.std() * std + 128
    return values.astype(np.float32)


@pytest.mark.parametrize('std', [0., .5, 1.9, 1.995, 2., 2.005, 2.1, 10.])
def test_decision_matches_original(std):
    patch = _patch(std)
    original = float(np.std(patch)) < 2.
    assert sd._low_texture(patch, StereoSearchConfig(certified_texture_gate=True)) == original
    assert sd._low_texture(patch, StereoSearchConfig()) == original


def test_near_threshold_uses_original_float32_path(monkeypatch):
    calls = []
    real = np.std
    monkeypatch.setattr(sd.np, 'std', lambda value: calls.append(1) or real(value))
    sd._low_texture(_patch(2.004), StereoSearchConfig(certified_texture_gate=True))
    assert calls == [1]
    calls.clear()
    sd._low_texture(_patch(5.), StereoSearchConfig(certified_texture_gate=True))
    assert calls == []


def test_full_verifier_identical_on_textured_scene():
    rng = np.random.default_rng(3)
    left = rng.uniform(0, 255, (120, 300)).astype(np.float32)
    left[:, :80] = 100 + rng.normal(0, .6, (120, 80))  # low-texture strip
    right = np.roll(left, -12, axis=1)
    pixels = np.c_[rng.uniform(20, 280, 300), rng.uniform(10, 110, 300)]
    a = verify_stereo_depth_candidates(left, right, pixels, StereoSearchConfig(), (0., 40.))
    b = verify_stereo_depth_candidates(left, right, pixels,
                                       StereoSearchConfig(certified_texture_gate=True), (0., 40.))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1] and list(a[1]) == list(b[1]) and a[1].get('low_texture', 0) > 0


def test_default_off():
    assert PerformanceConfig().fast_texture_gate is False
    assert StereoSearchConfig().certified_texture_gate is False
