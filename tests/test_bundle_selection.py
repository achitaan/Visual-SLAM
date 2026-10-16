"""Manufactured graph/row counts, independent of any optimizer result."""

from types import SimpleNamespace

import numpy as np
import pytest

from bundle_selection import select_bundle_neighborhood
from slam_state import Observation


def graph(edges, *, metric=True, cameras=8, reverse=False):
    """Each edge entry is one actual LM track; IDs are exact feature indices."""
    landmarks, keyframes = {}, {}
    for ident, observed in enumerate(edges):
        landmarks[ident] = SimpleNamespace(
            id=ident, observations={key: Observation(np.array([ident + .25, key + .5]),
                                                    ident - .75 if metric else None)
                                    for key in observed})
    for key in range(cameras):
        ids = [ident for ident, landmark in landmarks.items() if key in landmark.observations]
        keyframes[key] = SimpleNamespace(
            landmark_ids=np.array(ids, int),
            pixels=np.array([landmarks[ident].observations[key].pixel for ident in ids]).reshape(-1, 2))
    if reverse:
        landmarks = dict(reversed(list(landmarks.items())))
        keyframes = dict(reversed(list(keyframes.items())))
    return SimpleNamespace(metric=metric, keyframes=keyframes, landmarks=landmarks)


def test_old_actual_connection_and_required_anchor_are_retained():
    state = graph([[1, 7], [1, 2], [2, 3], [4, 5]])
    result = select_bundle_neighborhood(state, window=4)
    # Manufactured chain 7--1--2--3; recent-window anchor 4 consumes one slot.
    assert result.status == "ready"
    assert result.selected_ids == (1, 2, 4, 7)
    assert result.fixed_ids == (4,)
    assert result.landmark_ids == (0, 1)
    # Two stereo tracks have four observations; excluded track 2 also has one
    # fixed-world row at free camera 2: (4 + 1) * 3 scalar residuals.
    assert result.diagnostics["residual_rows"] == 15
    assert all(ident in state.landmarks for ident in result.landmark_ids)


def test_disconnected_newest_is_unsupported_without_fabricated_links():
    state = graph([[0, 1], [2, 3], [7]])
    result = select_bundle_neighborhood(state)
    # Newest has only a singleton; the old components cannot connect it.
    assert result.reason == "no_connected_neighbors"
    assert result.status == "unsupported"
    assert not result.diagnostics["traversal_truncated"]


def test_scalar_budget_counts_boundary_and_fixed_world_rows_for_both_policies():
    state = graph([[0, 5, 6, 7], [6, 7], [1, 7]])
    for policy in ("connected", "recent_budgeted"):
        result = select_bundle_neighborhood(state, policy=policy, window=3,
                                            max_landmarks=1, max_residual_rows=20)
        # Selected track: 4 stereo views = 12; excluded rows on free 6,7:
        # two from track 1 and one from track 2 = 9. Total 21, not 12.
        assert result.reason == "residual_row_budget_exceeded"
        assert result.diagnostics["residual_rows"] == 21
        assert result.diagnostics["boundary_residual_rows"] == 3
        assert result.diagnostics["fixed_world_residual_rows"] == 9


def test_duplicate_feature_orientation_does_not_inflate_connectivity():
    state = graph([[1, 7], [2, 7]])
    frame = state.keyframes[7]
    frame.landmark_ids = np.array([0, 0, 0, 1])
    frame.pixels = np.vstack([frame.pixels[0]] * 3 + [frame.pixels[1]])
    result = select_bundle_neighborhood(state, window=3)
    # One LM links each candidate; newer ID 2 wins despite three feature rows.
    assert result.selected_ids == (2, 5, 7)
    assert result.landmark_ids == (1,)


def test_distinct_landmarks_claiming_same_actual_pixel_are_unsupported():
    state = graph([[1, 7], [2, 7]])
    state.landmarks[1].observations[7].pixel = state.landmarks[0].observations[7].pixel.copy()
    result = select_bundle_neighborhood(state)
    # Detector proposals remain different, but the authoritative pixels collide.
    assert result.reason == "ambiguous_physical_ownership"


@pytest.mark.parametrize("limit,reason", [
    ({"max_candidate_landmarks": 1}, "candidate_landmark_budget_exceeded"),
    ({"max_candidate_observations": 1}, "candidate_observation_budget_exceeded"),
    ({"max_index_rows": 1}, "index_row_budget_exceeded"),
])
def test_bounded_traversal_reports_exhaustion_not_no_connectivity(limit, reason):
    result = select_bundle_neighborhood(graph([[1, 7], [2, 7]]), **limit)
    # Each limit is less than the explicit two-track seed workload.
    assert result.reason == reason
    assert result.diagnostics["traversal_truncated"]


def test_ties_and_monocular_anchors_are_stable_under_dictionary_reordering():
    edges = [[1, 7], [2, 7], [1, 2], [1, 7]]
    first = select_bundle_neighborhood(graph(edges, metric=False), window=5)
    second = select_bundle_neighborhood(graph(edges, metric=False, reverse=True), window=5)
    # Recent monocular window is 3..7: both required anchors 3,4 survive.
    assert first == second
    assert first.fixed_ids == (3, 4)
    # Tracks 0 and 3 have identical count/recency; identity 0 breaks the tie.
    assert first.landmark_ids.index(0) < first.landmark_ids.index(3)


def test_boundary_observation_missing_index_is_explicitly_unsupported():
    state = graph([[0, 6, 7]])
    state.keyframes[0].landmark_ids = np.empty(0, int)
    state.keyframes[0].pixels = np.empty((0, 2))
    result = select_bundle_neighborhood(state, policy="recent_budgeted", window=3)
    # Track 0 claims a boundary observation absent from that KF's index.
    assert result.reason == "observation_missing_from_index"


def test_invalid_budget_is_observable_to_caller_and_state_is_unchanged():
    state = graph([[1, 7]])
    before = state.keyframes[7].landmark_ids.copy()
    with pytest.raises(ValueError, match="positive integers"):
        select_bundle_neighborhood(state, max_residual_rows=0)
    # Selection owns no map writes, including its configuration failure path.
    np.testing.assert_array_equal(state.keyframes[7].landmark_ids, before)
