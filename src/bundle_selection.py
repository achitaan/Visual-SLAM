"""Bounded keyframe selection from existing, physically owned map observations.

Call while holding the map lock. Feature IDs are a proposal index, never new
observations. The production keyframe writer indexes accepted flow tracks too;
map-only clients without that index are unsupported. No map state is mutated.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BundleSelection:
    selected_ids: tuple[int, ...] = ()
    fixed_ids: tuple[int, ...] = ()
    landmark_ids: tuple[int, ...] = ()
    status: str = "unsupported"
    reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _Unsupported(Exception):
    pass


def select_bundle_neighborhood(
    state: Any, *, policy: str = "connected", window: int = 5,
    max_landmarks: int = 200, max_residual_rows: int = 6000,
    max_candidate_landmarks: int = 4000,
    max_candidate_observations: int = 40000,
    max_index_rows: int = 40000,
    required_fixed: tuple[int, ...] | None = None,
) -> BundleSelection:
    """Select cameras, retaining recent-window anchors and the newest camera.

    ``recent_budgeted`` is the control with identical ownership/budget checks.
    Connected expansion ranks shared *landmark identities*, not feature rows,
    then newer keyframe ID; landmark ranking remains count, recency, ID. All
    original observations of each chosen landmark count toward the budget,
    including observations outside the camera window. Fixed-world observations
    on initially free cameras count too. Later gauge fixing may reduce that
    conservative count, but this helper never relaxes gauge or acceptance rules.

    Traversal limits reject incomplete selections rather than claiming absence
    of older links. Errors in configuration raise ValueError; unavailable map
    evidence returns an explicit unsupported reason. The caller must retain the
    existing final gauge checks and verify its final residual count.
    """
    if policy not in ("connected", "recent_budgeted"):
        raise ValueError("policy must be 'connected' or 'recent_budgeted'")
    limits = (window, max_landmarks, max_residual_rows,
              max_candidate_landmarks, max_candidate_observations, max_index_rows)
    if any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
           or value <= 0 for value in limits):
        raise ValueError("selection limits must be positive integers")
    diag: dict[str, Any] = {
        "policy": policy, "max_residual_rows": int(max_residual_rows),
        "candidate_landmarks": 0, "candidate_observations": 0,
        "index_rows": 0, "traversal_truncated": False,
        "residual_rows": 0, "boundary_residual_rows": 0,
        "fixed_world_residual_rows": 0,
    }
    if len(state.keyframes) < 3:
        return BundleSelection(reason="insufficient_keyframes", diagnostics=diag)
    # Persistent IDs are chronological in MapState; sorting makes tie handling
    # independent of dictionary insertion order in restored/manufactured maps.
    recent = sorted(state.keyframes)[-window:]
    newest = recent[-1]
    fixed = set(recent[:1 if state.metric else 2] if required_fixed is None else required_fixed)
    if not fixed or not fixed.issubset(state.keyframes):
        raise ValueError("required_fixed must name existing fixed keyframes")
    if len(fixed | {newest}) > window:
        raise ValueError("window cannot retain required_fixed and newest keyframe")
    if 0 in state.keyframes and 0 == newest and 0 not in fixed:
        raise ValueError("origin keyframe must remain fixed")
    frame_ids: dict[int, set[int]] = {}
    tracks: dict[int, dict[int, Any]] = {}
    physical: dict[tuple[int, tuple[float, float]], int] = {}

    def pixel_key(value: Any) -> tuple[float, float]:
        raw = np.asarray(value)
        if (raw.shape != (2,) or not np.issubdtype(raw.dtype, np.number)
                or np.iscomplexobj(raw) or not np.isfinite(raw).all()):
            raise _Unsupported("invalid_observation_pixel")
        pixel = np.asarray(raw, np.float32)
        if not np.isfinite(pixel).all():
            raise _Unsupported("invalid_observation_pixel")
        return float(pixel[0]), float(pixel[1])

    def indexed_ids(keyframe_id: int) -> set[int]:
        if keyframe_id in frame_ids:
            return frame_ids[keyframe_id]
        frame = state.keyframes[keyframe_id]
        ids = np.asarray(frame.landmark_ids)
        pixels = np.asarray(frame.pixels)
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or np.issubdtype(ids.dtype, np.bool_) or pixels.shape != (len(ids), 2)):
            raise _Unsupported("invalid_keyframe_landmark_index")
        if diag["index_rows"] + len(ids) > max_index_rows:
            raise _Unsupported("index_row_budget_exceeded")
        diag["index_rows"] += len(ids)
        owners: dict[tuple[float, float], int] = {}
        result = set()
        for ident, pixel in zip(ids, pixels):
            ident = int(ident)
            if ident < 0 or ident not in state.landmarks:
                continue
            key = pixel_key(pixel)
            if key in owners and owners[key] != ident:
                raise _Unsupported("ambiguous_physical_ownership")
            owners[key] = ident
            result.add(ident)
        frame_ids[keyframe_id] = result
        return result

    def load_track(ident: int) -> None:
        if ident in tracks:
            return
        if len(tracks) >= max_candidate_landmarks:
            raise _Unsupported("candidate_landmark_budget_exceeded")
        landmark = state.landmarks[ident]
        if int(landmark.id) != ident:
            raise _Unsupported("inconsistent_landmark_identity")
        observations = landmark.observations
        if diag["candidate_observations"] + len(observations) > max_candidate_observations:
            raise _Unsupported("candidate_observation_budget_exceeded")
        diag["candidate_observations"] += len(observations)
        valid = {}
        for keyframe_id, observation in observations.items():
            if keyframe_id not in state.keyframes:
                continue
            key = (keyframe_id, pixel_key(observation.pixel))
            if key in physical and physical[key] != ident:
                raise _Unsupported("ambiguous_physical_ownership")
            if observation.right_u is not None and not np.isfinite(observation.right_u):
                raise _Unsupported("invalid_observation_right_pixel")
            physical[key] = ident
            valid[keyframe_id] = observation
        tracks[ident] = valid
        diag["candidate_landmarks"] = len(tracks)

    def load_frame(keyframe_id: int) -> None:
        for ident in sorted(indexed_ids(keyframe_id)):
            load_track(ident)
            if keyframe_id not in tracks[ident]:
                raise _Unsupported("index_without_observation")

    selected = set(fixed) | {newest}
    try:
        if policy == "recent_budgeted":
            # Explicit anchors may replace older recent slots, never the newest.
            selected.update(sorted(set(recent) - fixed, reverse=True)[:window - len(fixed)])
            for keyframe_id in sorted(selected):
                load_frame(keyframe_id)
        else:
            connected = {newest}
            load_frame(newest)
            had_connection = False
            while True:
                scores: dict[int, int] = {}
                for observations in tracks.values():
                    if connected.intersection(observations):
                        for keyframe_id in observations.keys() - connected:
                            scores[keyframe_id] = scores.get(keyframe_id, 0) + 1
                if not scores:
                    break
                had_connection = True
                # Anchors consume no additional camera slot and can join the
                # component when an actual track reaches them.
                admissible = [key for key in scores if key in selected or len(selected) < window]
                if not admissible:
                    break
                chosen = max(admissible, key=lambda key: (scores[key], key))
                selected.add(chosen)
                connected.add(chosen)
                load_frame(chosen)
            if not had_connection:
                raise _Unsupported("no_connected_neighbors")
            for keyframe_id in sorted(selected):
                load_frame(keyframe_id)
            diag["newest_component_ids"] = sorted(connected)
        free = selected - fixed
        # The origin cannot become free when an old connection reaches it.
        if 0 in selected:
            fixed.add(0)
            free.discard(0)
        eligible = [ident for ident, observations in tracks.items()
                    if len(selected.intersection(observations)) >= 2]
        eligible.sort(key=lambda ident: (
            -len(selected.intersection(tracks[ident])),
            -max(state.landmarks[ident].observations), ident))
        chosen_ids = eligible[:max_landmarks]
        diag["eligible_landmarks_pre_cap"] = len(eligible)
        chosen_set = set(chosen_ids)
        # Inspect boundary feature ownership too; it can conflict with a chosen
        # landmark even when the competing landmark is outside this local set.
        boundary = {key for ident in chosen_ids for key in tracks[ident]} - selected
        for keyframe_id in sorted(boundary):
            load_frame(keyframe_id)
        for ident, observations in tracks.items():
            if any(ident not in indexed_ids(key) for key in selected.intersection(observations)):
                raise _Unsupported("observation_missing_from_index")
        rows = []
        for ident in chosen_ids:
            for keyframe_id, observation in tracks[ident].items():
                if ident not in indexed_ids(keyframe_id):
                    raise _Unsupported("observation_missing_from_index")
                rows.append((ident, keyframe_id, observation, False))
        for ident, observations in tracks.items():
            if ident not in chosen_set and len(state.landmarks[ident].observations) >= 2:
                rows.extend((ident, key, observation, True)
                            for key, observation in observations.items() if key in free)
        for _ident, key, observation, held in rows:
            count = 3 if state.metric and observation.right_u is not None else 2
            diag["residual_rows"] += count
            if held:
                diag["fixed_world_residual_rows"] += count
            elif key not in selected:
                diag["boundary_residual_rows"] += count
        diag["observation_rows"] = len(rows)
        diag["selected_ids"] = sorted(selected)
        diag["fixed_ids"] = sorted(fixed)
        if diag["residual_rows"] > max_residual_rows:
            raise _Unsupported("residual_row_budget_exceeded")
        return BundleSelection(tuple(sorted(selected)), tuple(sorted(fixed)),
                               tuple(chosen_ids), "ready", None, diag)
    except _Unsupported as error:
        reason = str(error)
        diag["traversal_truncated"] = reason in {
            "index_row_budget_exceeded", "candidate_landmark_budget_exceeded",
            "candidate_observation_budget_exceeded",
        }
        return BundleSelection(tuple(sorted(selected)), tuple(sorted(fixed)),
                               reason=reason, diagnostics=diag)
