"""Differential tests against the unchanged aliased-measurement reference path."""
import numpy as np
import pytest
from shared_slam import SharedSlam


@pytest.mark.parametrize('seed', range(5))
def test_singleton_shortcut_preserves_all_rows_and_tolerance_boundaries(seed):
    rng = np.random.default_rng(seed)
    pixels = rng.normal(size=(200, 2)).astype(np.float32)
    points = rng.normal(size=(200, 3))
    right = rng.normal(size=200)
    # Include invalid geometry and coordinates, signed zero, finite extremes,
    # exact aliases and disagreements around the existing tolerance boundary.
    pixels[10:15] = pixels[0]
    points[10:15] = points[0]
    right[10:15] = right[0]
    points[14, 0] += 1.01e-6 + abs(points[0, 0])*1.01e-6
    pixels[20:22] = [0., -0.]
    points[21] = points[20]
    right[21] = right[20]
    points[30, 0] = np.nan
    points[31, 1] = np.inf
    points[32] = np.finfo(float).max
    right[33] = -np.inf
    pixels[34, 0] = np.nan
    pixels[35, 0] = np.inf
    for order in (np.arange(200), rng.permutation(200)):
        with np.errstate(over='ignore', invalid='ignore'):
            expected = SharedSlam._unique_supported_feature_rows(pixels[order], points[order], right[order])
            actual = SharedSlam._unique_supported_feature_rows(pixels[order], points[order], right[order], singleton_fast=True)
        np.testing.assert_array_equal(actual, expected)


def test_empty_and_mismatched_lengths_keep_original_contract():
    assert SharedSlam._unique_supported_feature_rows([], [], [], singleton_fast=True).size == 0
    assert SharedSlam._unique_supported_feature_rows([[1, 2]], [], [], singleton_fast=True).size == 0
