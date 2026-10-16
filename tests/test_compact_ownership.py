"""Scalar ownership claims must preserve the frozen set-based oracle."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_owned_observation import tracker, equal
from owned_observation import OwnedObservation
from slam_state import Observation
from shared_slam import SharedSlam


@pytest.mark.parametrize('compact', [False, True])
def test_claims_repeated_ids_three_owners_invalid_and_missing(compact, monkeypatch):
    frame = SimpleNamespace(pixels=np.empty((0, 2)), landmark_ids=np.empty(0, int))
    slam = tracker({0: frame, 1: frame})
    slam.performance = SimpleNamespace(compact_ownership=compact)
    rows = [SimpleNamespace(id=i, observations={0: kind(pixel), 9: kind([0, 0])})
            for i, kind, pixel in [(1, OwnedObservation, [1, 2]),
                                   (1, Observation, [1, 2]),
                                   (2, OwnedObservation, [1, 2]),
                                   (3, Observation, [1, 2]),
                                   (4, OwnedObservation, [np.nan, 2]),
                                   (5, OwnedObservation, [3, 4])]]
    assert equal(slam, rows) == {1, 2, 3}
    rows[2].observations[0].pixel = [9, 8]
    assert equal(slam, rows) == {1, 3}
    monkeypatch.setattr(SharedSlam, '_physical_pixel_key', staticmethod(lambda p: (0., 0.)))
    assert equal(slam, rows) == {1, 2, 3, 5}
