"""Independent NCC arithmetic and CPU-authoritative shadow contract tests."""

import numpy as np
import pytest

import stereo_depth_accelerated as shadow
from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates


def images():
    rng = np.random.default_rng(905)
    left = rng.uniform(0, 255, (64, 160)).astype(np.float32)
    right = np.empty_like(left)
    right[:, :-8] = left[:, 8:]
    right[:, -8:] = 0
    return left, right


def numpy_ncc(batch):
    """Definition: dot centered vectors divided by their Euclidean norms."""
    result = np.empty(batch.valid.shape)
    for row, (patch, strip) in enumerate(zip(batch.patches, batch.strips)):
        p = patch.astype(float).ravel()
        p -= p.mean()
        for column in range(result.shape[1]):
            w = strip[:, column:column + patch.shape[1]].astype(float).ravel()
            w -= w.mean()
            norm = np.linalg.norm(p) * np.linalg.norm(w)
            result[row, column] = np.clip(np.dot(p, w) / norm, -1, 1) if norm else 0
    return result


def test_opencv_component_matches_independent_normalized_centered_dot_product():
    left, right = images()
    batch = shadow.prepare_search_batch(left, right, [[80., 30.], [90.25, 31.5]],
                                        config=StereoSearchConfig(max_disparity=24))
    # Independent centered-dot-product definition above; tolerance covers OpenCV
    # float32 NCC, rather than asserting bitwise backend equivalence.
    np.testing.assert_allclose(shadow.opencv_ncc_scores(batch), numpy_ncc(batch), atol=2e-6, rtol=0)


@pytest.mark.parametrize("backend", ["torch", "cupy"])
@pytest.mark.parametrize("direction", [-1, 1])
def test_optional_cuda_scores_match_numpy_definition_in_bounded_chunks(backend, direction):
    pytest.importorskip(backend)
    try:
        engine = shadow.CudaNccBackend(backend)
    except RuntimeError as error:
        pytest.skip(str(error))
    left, right = images()
    if direction == 1:
        left, right = right, left
    batch = shadow.prepare_search_batch(left, right, [[80., 30.], [90.25, 31.5]],
                                        direction=direction, disparity_bounds=(2.5, 19.5),
                                        config=StereoSearchConfig(max_disparity=24))
    actual, timing = engine.scores(batch, query_chunk=1, disparity_chunk=3)
    # Independent float64 definition, with bounded reduction roundoff tolerance.
    np.testing.assert_allclose(actual, numpy_ncc(batch), atol=1e-12, rtol=0)
    assert timing["h2d_bytes"] == batch.patches.nbytes + batch.strips.nbytes
    assert timing["d2h_bytes"] == actual.nbytes


@pytest.mark.parametrize("case", ["ordinary", "threshold", "near_tie", "texture", "border", "offset", "reverse"])
def test_shadow_preserves_entire_cpu_decision_contract_even_with_bad_gpu_scores(monkeypatch, case):
    left, right = images()
    pixels = np.array([[80., 30.], [100.25, 31.5], [np.nan, 20.]])
    config = StereoSearchConfig(max_disparity=24)
    bounds = (0., 24.)
    if case == "threshold":
        config = StereoSearchConfig(max_disparity=24, minimum_correlation=.999999)
    elif case == "near_tie":
        left = np.tile(np.array([0., 30., 90., 200.], np.float32), (64, 40))
        right = left.copy()
    elif case == "texture":
        left.fill(20.)
    elif case == "border":
        pixels = np.array([[0., 0.], [159., 63.], [5., 5.]])
    elif case == "offset":
        bounds = (7.25, 8.75)
    elif case == "reverse":
        config = StereoSearchConfig(max_disparity=24, round_trip_px=1e-8)

    class DeliberatelyWrongBackend:
        def __init__(self, name):
            pass

        def scores(self, batch):
            return np.full(batch.valid.shape, -1.), {}

    monkeypatch.setattr(shadow, "CudaNccBackend", DeliberatelyWrongBackend)
    expected, expected_counts = verify_stereo_depth_candidates(left, right, pixels, config, bounds)
    actual, counts, diagnostics = shadow.verify_stereo_depth_candidates_shadow(
        left, right, pixels, config=config, disparity_bounds=bounds)
    # Public original oracle defines positions, reason precedence, order, and
    # reverse search. Shadow scores deliberately cannot influence any of them.
    np.testing.assert_array_equal(actual, expected)
    assert counts == expected_counts
    assert diagnostics["cpu_fallback_queries"] == len(pixels)
    assert diagnostics["accelerated_decisions"] == 0


@pytest.mark.parametrize('error_type', [ImportError, RuntimeError, MemoryError])
def test_missing_optional_backend_falls_back_without_changing_rejection_counts(monkeypatch, error_type):
    def unavailable(name):
        raise error_type("optional test backend unavailable")

    monkeypatch.setattr(shadow, "CudaNccBackend", unavailable)
    left, right = images()
    pixels = [[80., 30.]]
    expected, expected_counts = verify_stereo_depth_candidates(left, right, pixels)
    actual, counts, diagnostics = shadow.verify_stereo_depth_candidates_shadow(left, right, pixels)
    # Optional dependency failure is metadata; correspondence counters stay CPU's.
    np.testing.assert_array_equal(actual, expected)
    assert counts == expected_counts
    assert diagnostics["status"] == "cpu_fallback"
    assert diagnostics["backend_error_type"] == error_type.__name__


def test_calibrated_domain_strict_bounds_and_query_budget_are_explicit():
    left, right = images()
    batch = shadow.prepare_search_batch(left, right, [[80., 30.]], disparity_bounds=(7., 9.))
    # Strict calibrated domain (7,9) admits only integer disparity 8.
    assert np.count_nonzero(batch.valid) == 1
    assert batch.positions[batch.valid].tolist() == [72.]
    with pytest.raises(ValueError, match="128"):
        shadow.prepare_search_batch(left, right, np.zeros((129, 2)))
    with pytest.raises(ValueError, match="calibrated"):
        shadow.verify_stereo_depth_candidates_shadow(left, right, [[80., 30.]], disparity_bounds=(-1., 9.))
