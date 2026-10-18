"""Damped block equations, robust scaling and isolated TRF dispatch contracts."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.linalg import lstsq
from scipy.sparse import csr_matrix

import bundle_schur
import bundle_solver
from bundle_schur import SchurLimits, UnsupportedSchur, solve_damped_image_blocks
from shared_slam import MappingConfig
from test_bundle_jacobian import small_map


def block_problem(seed=61):
    rng = np.random.default_rng(seed)
    rows = [row for row in np.eye(15)]
    for point in range(3):
        for _ in range(12):
            row = np.zeros(15)
            row[:6] = rng.normal(size=6)
            row[6+3*point:9+3*point] = rng.normal(size=3)
            rows.append(row)
    matrix = csr_matrix(np.asarray(rows))
    rhs = rng.normal(size=len(rows))
    return matrix, rhs


@pytest.mark.parametrize('damping', [0., .01, 2.])
def test_block_step_matches_independent_augmented_svd(damping):
    A, b = block_problem()
    value, certificate = solve_damped_image_blocks(A, b, damping, 6)
    augmented = np.vstack((A.toarray(), damping*np.eye(A.shape[1])))
    # Oracle is an independent full augmented least-squares solve; damping
    # applies equally to camera and landmark coordinates in this objective.
    expected = lstsq(augmented, np.r_[b, np.zeros(A.shape[1])], lapack_driver='gelsd')[0]
    np.testing.assert_allclose(value, expected, atol=2e-12, rtol=2e-11)
    assert certificate['relative_normal_gradient'] < 1e-10


def test_huge_robust_modified_residual_cannot_mask_weak_step():
    # Exact rational manufactured solution: top rows are I. Extra b correction
    # d^2*x makes A.T*b=(A.T*A+d^2*I)*x. The final row contributes exactly 1
    # to the first RHS coordinate and is cancelled in its identity row.
    rng = np.random.default_rng(41)
    rows = list(np.eye(15))
    for point in range(3):
        for _ in range(8):
            row = np.zeros(15)
            row[:6] = rng.integers(-2, 3, 6)
            row[6+3*point:9+3*point] = rng.integers(-2, 3, 3)
            rows.append(row)
    A = np.asarray(rows); known = np.arange(15)/2; damping = .5
    b = A@known + np.r_[damping**2*known, np.zeros(len(A)-15)]
    final = np.zeros(15); final[0] = 2.**-30
    A = csr_matrix(np.vstack((A, final))); b = np.r_[b, 2.**30]; b[0] -= 1
    value, certificate = solve_damped_image_blocks(A, b, damping, 6)
    # known[0]=0, so the tiny new diagonal does not change the exact solution.
    np.testing.assert_allclose(value, known, atol=1e-9, rtol=1e-10)
    assert certificate['relative_normal_gradient'] <= 1e-10


def test_rejects_cross_landmark_factor_before_solve():
    A, b = block_problem(); A = A.tolil(); A[0, 6] = 1.; A[0, 9] = 1.
    with pytest.raises(UnsupportedSchur, match='coupled_landmark_factor'):
        solve_damped_image_blocks(A.tocsr(), b, .1, 6)


def test_singular_and_ill_conditioned_blocks_retain_reference_path():
    A, b = block_problem(); A = A.tolil(); A[:, 6:9] = 0.
    with pytest.raises(UnsupportedSchur, match='singular_landmark_block'):
        solve_damped_image_blocks(A.tocsr(), b, 0., 6)
    A, b = block_problem()
    with pytest.raises(UnsupportedSchur, match='ill_conditioned'):
        solve_damped_image_blocks(A, b, .1, 6,
                                  limits=SchurLimits(max_point_condition=1.00001))


def test_workspace_and_nonfinite_admission():
    A, b = block_problem()
    with pytest.raises(UnsupportedSchur, match='workspace_budget'):
        solve_damped_image_blocks(A, b, .1, 6, limits=SchurLimits(max_workspace_bytes=1))
    b[0] = np.nan
    with pytest.raises(UnsupportedSchur, match='nonfinite'):
        solve_damped_image_blocks(A, b, .1, 6)


def solver_options(A):
    return dict(jac_sparsity=A.astype(bool), x_scale=np.ones(A.shape[1]),
                loss='huber', f_scale=2., max_nfev=30, tr_solver='lsmr',
                tr_options=dict(atol=1e-12, btol=1e-12, maxiter=500))


def test_fallback_preserves_precise_solver_and_installed_globals(monkeypatch):
    A, b = block_problem()
    original_hook = bundle_solver._trf.lsmr
    def unavailable(*args, **kwargs):
        raise UnsupportedSchur('manufactured_unsupported_system')
    monkeypatch.setattr(bundle_schur, 'solve_damped_image_blocks', unavailable)
    expected = bundle_solver.least_squares(lambda x: A@x-b, np.zeros(15), **solver_options(A))
    report = {}
    actual = bundle_schur.schur_least_squares(
        lambda x: A@x-b, np.zeros(15), camera_columns=6, point_limit=15,
        report=report, **solver_options(A))
    # Identical reference solver, operands, tolerances, and outer algorithm.
    np.testing.assert_array_equal(actual.x, expected.x)
    assert bundle_solver._trf.lsmr is original_hook
    assert report['effective'] == 'reference_lsmr'
    assert report['fallback_reasons']['manufactured_unsupported_system'] > 0


def test_dispatch_reports_are_private_to_each_solve():
    A, b = block_problem()
    def run(multiplier):
        report = {}
        result = bundle_schur.schur_least_squares(
            lambda x: A@x-multiplier*b, np.zeros(15), camera_columns=6,
            point_limit=15, report=report, **solver_options(A))
        return result, report
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(run, [1., 1.2]))
    assert first[1] is not second[1]
    assert first[1]['schur_calls'] > 0 and second[1]['schur_calls'] > 0
    assert not np.array_equal(first[0].x, second[0].x)


def test_unknown_scipy_kernel_uses_unmodified_reference(monkeypatch):
    A, b = block_problem(); report = {}
    monkeypatch.setattr(bundle_solver, '_specialized_solver',
                        lambda step: bundle_solver.original_least_squares)
    actual = bundle_schur.schur_least_squares(
        lambda x: A@x-b, np.zeros(15), camera_columns=6, point_limit=15,
        report=report, **solver_options(A))
    expected = bundle_solver.least_squares(lambda x: A@x-b, np.zeros(15), **solver_options(A))
    # Unsupported private APIs select the exact reference path, with a reason.
    np.testing.assert_array_equal(actual.x, expected.x)
    assert report['fallback_reasons'] == {'unsupported_scipy_kernel': 1}


def test_real_bundle_recovers_manufactured_stereo_camera():
    from local_bundle import local_bundle_adjustment
    state, matrix = small_map(); state.keyframes[2].pose[0, 3] += .04
    report = local_bundle_adjustment(state, matrix, .2, disparity_offset=6.5,
                                    max_landmarks=20, solver_accuracy='precise',
                                    linear_solver='schur')
    assert report['applied']
    assert report['linear_solver']['schur_calls'] > 0
    # small_map's observations were generated at camera-2 translation [.8,0,0]
    # with known stereo baseline, independently of the new linear solver.
    np.testing.assert_allclose(state.keyframes[2].pose[:3, 3], [.8, 0., 0.], atol=1e-3)
    assert report['affected_final_cost'] < report['affected_initial_cost']*1e-4


@pytest.mark.parametrize('change', [dict(bundle_linear_solver='bad'),
    dict(bundle_linear_solver='schur'),
    dict(bundle_linear_solver='schur', bundle_solver_accuracy='precise', loop_mode='live')])
def test_invalid_configuration_fails_before_processing(change):
    with pytest.raises(ValueError, match='Schur|bundle_linear_solver'):
        MappingConfig(**change)


def test_schur_scope_rejects_augmented_or_changed_chart():
    from local_bundle import local_bundle_adjustment
    state, matrix = small_map()
    with pytest.raises(ValueError, match='original precise'):
        local_bundle_adjustment(state, matrix, .2, solver_accuracy='precise',
                                linear_solver='schur', jacobian_mode='analytic')
