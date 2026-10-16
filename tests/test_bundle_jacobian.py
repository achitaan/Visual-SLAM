"""Derivative contracts for additive Rodrigues/world-XYZ image bundle rows."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative, group_columns
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

import local_bundle
from bundle_jacobian import ImageBundleJacobian
from pose_observability import _observation_jacobians
from slam_state import MapState, MappingKeyframe, Observation


def image_problem(rotvec=(0.13, -0.08, 0.06), matrix=None, point=None):
    """Independent scalar residual with a fixed camera and a fixed-point row."""
    K = np.array([[250., 3., 320.], [1., 240., 220.], [.001, -.002, 1.]]) if matrix is None else matrix
    x = np.r_[rotvec, [.2, -.1, .05],
              [.4, .3, 5.] if point is None else point, [-.2, .6, 7.]]
    camera_indices = np.array([0, 1, 1, 1])
    point_indices = np.array([0, 0, 1, -1])
    fixed = np.zeros((4, 3)); fixed[-1] = [.7, -.4, 8.]
    pixels = np.array([[330., 220.], [320., 210.], [310., 230.], [340., 210.]])
    right = np.array([310., np.nan, 290., 310.])
    mask = np.array([[True, True, True], [True, True, False],
                     [True, True, True], [True, True, True]])

    def cameras(vector):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, :3, :3] = Rotation.from_rotvec(vector[:3]).as_matrix()
        poses[1, :3, 3] = vector[3:6]
        return poses

    def residual(vector):
        poses = cameras(vector)
        points = vector[6:].reshape(-1, 3)
        values = []
        for row, (cam, idx) in enumerate(zip(camera_indices, point_indices)):
            world = points[idx] if idx >= 0 else fixed[row]
            p = poses[cam, :3, :3].T @ (world - poses[cam, :3, 3])
            if p[2] <= 0:
                values.extend([1e4] * int(mask[row].sum()))
                continue
            h = K @ p
            uv = h[:2] / max(h[2], 1e-9)
            # Rectified right coordinate is unclipped and uses the calibrated
            # principal-point disparity offset, independently of left clipping.
            error = np.r_[np.clip(uv - pixels[row], -1e4, 1e4),
                          uv[0] - K[0, 0] * .2 / max(p[2], 1e-9) - 6.5 - right[row]]
            values.extend(error[mask[row]])
        return np.asarray(values)

    pattern = np.zeros((int(mask.sum()), len(x)))
    start = 0
    for camera, point_id, components in zip(camera_indices, point_indices, mask.sum(axis=1)):
        if camera == 1:
            pattern[start:start + components, :6] = 1
        if point_id >= 0:
            pattern[start:start + components, 6 + 3 * point_id:9 + 3 * point_id] = 1
        start += components
    pattern = csr_matrix(pattern)
    jac = ImageBundleJacobian(
        residual=residual, camera_poses=cameras, camera_indices=camera_indices,
        camera_offsets=np.array([-1, 0]), point_indices=point_indices,
        fixed_points=fixed, point_offset=6, point_limit=len(x), pixels=pixels,
        component_mask=mask, matrix=K, baseline=.2, sparsity=pattern)
    return x, residual, jac, (cameras, camera_indices, point_indices, fixed, pixels, right, mask, K)


def central_difference(residual, x, scales):
    delta = 2e-5
    return np.column_stack([
        (residual(x + delta * direction) - residual(x - delta * direction)) / (2 * delta)
        for direction in np.diag(scales)
    ])


@pytest.mark.parametrize("rotvec", [(0., 0., 0.), (1e-9, -2e-9, 3e-9), (.13, -.08, .06)])
def test_scaled_smooth_derivatives_match_independent_central_differences(rotvec):
    x, residual, jac, _ = image_problem(rotvec)
    scales = np.r_[np.ones(3), np.full(9, .2)]
    actual = jac(x).toarray() * scales
    expected = central_difference(residual, x, scales)
    # Source: central differences of the independent pinhole/right-coordinate
    # equations above, in scaled perturbation directions (O(delta**2) error).
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
    assert jac.fallback_calls == 0


def test_batched_blocks_agree_with_existing_raw_observability_derivatives():
    x, _, jac, data = image_problem()
    cameras, cam_indices, point_indices, fixed, pixels, right, mask, K = data
    expected = np.zeros(jac.sparsity.shape)
    start = 0
    for row, (cam, idx) in enumerate(zip(cam_indices, point_indices)):
        point = x[6:].reshape(-1, 3)[idx] if idx >= 0 else fixed[row]
        values, pose_jac, point_jac = _observation_jacobians(
            cameras(x)[cam], x[:3] if cam else np.zeros(3), point,
            pixels[row], right[row], mask[row], K, .2, 6.5)
        if cam:
            expected[start:start + len(values), :6] = pose_jac
        if idx >= 0:
            expected[start:start + len(values), 6 + 3 * idx:9 + 3 * idx] = point_jac
        start += len(values)
    # Source: existing raw observation chain rule, before robust weighting or
    # variable scaling; fixed-camera/fixed-point blocks must remain absent.
    np.testing.assert_allclose(jac(x).toarray(), expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("point,matrix", [
    ([.4, .3, -5.], np.diag([250., 240., 1.])),
    ([.4, .3, 5.], np.array([[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., -1.]])),
    ([400., .3, 5.], np.diag([250., 240., 1.])),
])
def test_behind_camera_clamped_denominator_and_clipped_left_rows(point, matrix):
    x, residual, jac, _ = image_problem(point=point, matrix=matrix)
    scales = np.r_[np.ones(3), np.full(9, .2)]
    # Source: piecewise constant cheirality/left-clip branches, and the linear
    # clamped homogeneous projection, differentiated independently above.
    np.testing.assert_allclose(jac(x).toarray() * scales,
                               central_difference(residual, x, scales),
                               atol=1e-7, rtol=1e-6)
    assert jac.fallback_calls == 0


@pytest.mark.parametrize("boundary", ["depth", "clip", "homogeneous"])
def test_kinks_use_the_same_sparse_forward_difference_as_scipy(boundary):
    matrix = np.diag([250., 240., 1.])
    point = [.4, .3, 0.] if boundary == "depth" else [.4, .3, 5.]
    if boundary == "homogeneous":
        matrix[2] = [0., 0., 2e-10]
    x, residual, jac, _ = image_problem(point=point, matrix=matrix)
    if boundary == "clip":
        # First observation is on the fixed identity camera: u = 250*x/z.
        x[6] = (1e4 + jac.pixels[0, 0]) * x[8] / 250.
    expected = approx_derivative(residual, x, method="2-point",
                                 sparsity=(jac.sparsity, group_columns(jac.sparsity)))
    # Source: SciPy's exact default sparse forward-difference convention at a
    # nondifferentiable boundary, rather than a selected analytic subgradient.
    np.testing.assert_array_equal(jac(x).toarray(), expected.toarray())
    assert jac.fallback_calls == 1


def small_map(metric=True):
    K = np.array([[250., 0., 320.], [0., 250., 240.], [0., 0., 1.]])
    state = MapState(metric=metric)
    points = np.random.default_rng(73).uniform([-1., -1., 5.], [1., 1., 9.], (24, 3))
    for i in range(3):
        pose = np.eye(4); pose[0, 3] = .4 * i
        state.keyframes[i] = MappingKeyframe(
            i, i, pose, np.empty((0, 2)), np.empty((0, 128)), np.empty(0, int))
    for idx, point in enumerate(points):
        observations = {}
        for i in range(3):
            p = point - state.keyframes[i].pose[:3, 3]
            h = K @ p; uv = h[:2] / h[2]
            right = uv[0] - 250. * .2 / p[2] - 6.5 if metric and (idx + i) % 2 else None
            observations[i] = Observation(uv, right)
        state.add_landmark(point, np.ones(128), 0, observations)
    return state, K


@pytest.mark.parametrize("metric", [False, True])
def test_production_solver_receives_exact_row_order_and_unscaled_jacobian(monkeypatch, metric):
    state, K = small_map(metric)
    calls = []

    def solver(residual, initial, **options):
        jac = options["jac"](initial)
        scale = options["x_scale"]
        # Source: independent central differences of the production residual
        # at its actual solver boundary, with SciPy's variable scale applied once.
        np.testing.assert_allclose(jac.toarray() * scale,
                                   central_difference(residual, initial, scale),
                                   atol=1e-7, rtol=1e-6)
        assert options["loss"] == "huber"
        assert options["tr_options"]["atol"] == 1e-12
        calls.append(True)
        return SimpleNamespace(x=initial, nfev=1, success=True)

    monkeypatch.setattr(local_bundle, "least_squares", solver)
    report = local_bundle.local_bundle_adjustment(
        state, K, .2, max_landmarks=20, disparity_offset=6.5,
        jacobian_mode="analytic", solver_accuracy="precise", profile_solver=True)
    assert calls == [True]
    assert report["solver_jacobian_effective"] == "analytic"
    assert report["solver_call_profile"]["jacobian_calls"] == 1
    assert report["solver_call_profile"]["residual_calls"] > 1


def test_unsupported_provider_scope_preserves_numeric_solver(monkeypatch):
    state, K = small_map()

    def solver(residual, initial, **options):
        assert "jac" not in options
        return SimpleNamespace(x=initial, nfev=1, success=True)

    monkeypatch.setattr(local_bundle, "least_squares", solver)
    report = local_bundle.local_bundle_adjustment(
        state, K, .2, max_landmarks=20, disparity_offset=6.5,
        jacobian_mode="analytic", source_history_provider=lambda payload: ([], {}))
    assert report["solver_jacobian_effective"] == "finite_difference"
    assert report["solver_jacobian_fallback_reason"] == "augmented_model_or_chart_not_supported"


def test_invalid_jacobian_mode_is_explicit():
    state, K = small_map()
    with pytest.raises(ValueError, match="jacobian_mode"):
        local_bundle.local_bundle_adjustment(state, K, jacobian_mode="unknown")


def test_real_scipy_analytic_solve_recovers_manufactured_camera_pose():
    state, K = small_map()
    state.keyframes[2].pose[0, 3] += .04
    report = local_bundle.local_bundle_adjustment(
        state, K, .2, max_landmarks=20, disparity_offset=6.5,
        jacobian_mode="analytic", solver_accuracy="precise", profile_solver=True)
    assert report["applied"]
    assert report["affected_final_cost"] < report["affected_initial_cost"] * 1e-4
    # Source: manufactured observations in small_map use camera 2 at x=.8,
    # identity rotation and zero y/z; stereo baseline fixes metric scale.
    np.testing.assert_allclose(state.keyframes[2].pose[:3, 3], [.8, 0., 0.], atol=1e-3)
    assert report["solver_call_profile"]["jacobian_calls"] > 0
    assert report["solver_jacobian_numerical_fallback_calls"] == 0


def test_default_keeps_original_numeric_solver_contract(monkeypatch):
    state, K = small_map()

    def solver(residual, initial, **options):
        assert "jac" not in options
        assert "tr_options" not in options
        assert options["max_nfev"] == 30
        assert options["tr_solver"] == "lsmr"
        return SimpleNamespace(x=initial, nfev=1, success=True)

    monkeypatch.setattr(local_bundle, "least_squares", solver)
    report = local_bundle.local_bundle_adjustment(state, K, .2, disparity_offset=6.5)
    assert report["solver_jacobian_effective"] == "finite_difference"
    assert "solver_call_profile" not in report
