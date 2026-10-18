"""Opt-in damped landmark elimination inside the unchanged SciPy TRF loop.

Only the original image/world-point layout is supported. This is an inner
linear-solver experiment, not a different residual, loss, gauge or pose chart.
Numerically unsafe/unsupported systems retain the original precise LSMR path.
"""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import lsmr

import bundle_solver


class UnsupportedSchur(ValueError):
    """The reference linear solver must handle this system."""


@dataclass(frozen=True)
class SchurLimits:
    max_rows: int = 20000
    max_variables: int = 2048
    max_camera_columns: int = 60
    max_nnz: int = 300000
    max_workspace_bytes: int = 32 * 1024**2
    max_point_condition: float = 1e12
    max_camera_condition: float = 1e10
    relative_gradient_tolerance: float = 1e-10

    def __post_init__(self):
        for name in ('max_rows', 'max_variables', 'max_camera_columns', 'max_nnz',
                     'max_workspace_bytes'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError('Schur workspace limits must be positive integers')
        for name in ('max_point_condition', 'max_camera_condition'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 1:
                raise ValueError('Schur condition limits must be finite and at least one')
        if not 0 < self.relative_gradient_tolerance < 1:
            raise ValueError('Schur gradient tolerance must be between zero and one')


def solve_damped_image_blocks(matrix, rhs, damping, camera_columns, *, limits=None):
    """Solve min ||A*x-b||^2+damping^2*||x||^2 with independent XYZ blocks.

    ``A`` is already scaled/robust-modified by SciPy; no weighting is applied
    here. Damping is included in both partitions. Positive numerical curvature
    and a normal-gradient check are solver certificates, not measurement rank
    or covariance estimates. No artificial damping or pose prior is added.
    """
    limits = limits or SchurLimits()
    if (not issparse(matrix) or matrix.format != 'csr'
            or matrix.dtype != np.float64):
        raise UnsupportedSchur('requires_float64_csr')
    if (not isinstance(camera_columns, (int, np.integer))
            or isinstance(camera_columns, (bool, np.bool_))):
        raise UnsupportedSchur('invalid_camera_partition')
    nc = int(camera_columns)
    m, n = matrix.shape
    if nc < 1 or nc >= n or (n-nc) % 3:
        raise UnsupportedSchur('invalid_camera_partition')
    if (m > limits.max_rows or n > limits.max_variables
            or nc > limits.max_camera_columns or matrix.nnz > limits.max_nnz):
        raise UnsupportedSchur('matrix_budget_exceeded')
    npnt = (n-nc)//3
    # Conservative bound includes input copies, sparse products, dense blocks,
    # back-substitution arrays, and certificates; admission precedes copies.
    workspace = (32*matrix.nnz + 64*(m+n) + 8*(4*nc*nc+24*npnt+12*nc*npnt))
    if workspace > limits.max_workspace_bytes:
        raise UnsupportedSchur('workspace_budget_exceeded')
    b = np.asarray(rhs)
    if (b.shape != (m,) or b.dtype != np.float64 or not np.isfinite(b).all()
            or not np.isfinite(matrix.data).all() or not np.isfinite(damping)
            or damping < 0):
        raise UnsupportedSchur('nonfinite_or_invalid_linear_system')
    A = matrix.copy()
    A.check_format(full_check=True)
    A.sum_duplicates()
    A.sort_indices()
    cameras, points = A[:, :nc], A[:, nc:]
    point_rows = points.tocoo()
    active = point_rows.data != 0
    owners = point_rows.col[active]//3
    row_min = np.full(m, npnt, np.intp)
    row_max = np.full(m, -1, np.intp)
    np.minimum.at(row_min, point_rows.row[active], owners)
    np.maximum.at(row_max, point_rows.row[active], owners)
    if np.any((row_max >= 0) & (row_min != row_max)):
        raise UnsupportedSchur('coupled_landmark_factor')

    C_sparse = (points.T @ points).tocoo()
    if np.any(C_sparse.row//3 != C_sparse.col//3):
        raise UnsupportedSchur('coupled_landmark_normal_blocks')
    C = np.zeros((npnt, 3, 3))
    np.add.at(C, (C_sparse.row//3, C_sparse.row%3, C_sparse.col%3), C_sparse.data)
    C += damping**2*np.eye(3)[None]
    eigen = np.linalg.eigvalsh(C)
    if np.any(eigen[:, 0] <= 0) or not np.isfinite(eigen).all():
        raise UnsupportedSchur('singular_landmark_block')
    point_condition = float(np.max(eigen[:, -1]/eigen[:, 0]))
    if point_condition > limits.max_point_condition:
        raise UnsupportedSchur('ill_conditioned_landmark_block')
    E = (cameras.T @ points).toarray()
    Et = E.T.reshape(npnt, 3, nc)
    CsolveE = np.linalg.solve(C, Et)
    B = (cameras.T @ cameras).toarray()+damping**2*np.eye(nc)
    reduced = B-np.einsum('pai,paj->ij', Et, CsolveE)
    reduced = .5*(reduced+reduced.T)
    spectrum = np.linalg.eigvalsh(reduced)
    if spectrum[0] <= 0 or not np.isfinite(spectrum).all():
        raise UnsupportedSchur('singular_reduced_camera_system')
    camera_condition = float(spectrum[-1]/spectrum[0])
    if camera_condition > limits.max_camera_condition:
        raise UnsupportedSchur('ill_conditioned_reduced_camera_system')
    factor = cho_factor(reduced, lower=True, check_finite=False)

    def solve_normal(normal_rhs):
        point_rhs = normal_rhs[nc:].reshape(npnt, 3)
        Csolveg = np.linalg.solve(C, point_rhs[..., None])[..., 0]
        dc = cho_solve(factor, normal_rhs[:nc]-E@Csolveg.ravel(), check_finite=False)
        dp = Csolveg-np.einsum('pai,i->pa', CsolveE, dc)
        return np.r_[dc, dp.ravel()]

    normal_rhs = np.asarray(A.T @ b)
    solution = solve_normal(normal_rhs)
    # Scale by the actual normal RHS, not ||b||: robust clipping can produce
    # a huge irreducible modified residual that masks important weak steps.
    rhs_norm = max(float(np.linalg.norm(normal_rhs)), np.finfo(float).tiny)
    refinements = 0
    while True:
        gradient = np.asarray(A.T @ (A@solution-b))+damping**2*solution
        relative_gradient = float(np.linalg.norm(gradient)/rhs_norm)
        if (np.isfinite(solution).all() and np.isfinite(relative_gradient)
                and relative_gradient <= limits.relative_gradient_tolerance):
            break
        if refinements == 2 or not np.isfinite(gradient).all():
            raise UnsupportedSchur('normal_gradient_certificate_failed')
        solution += solve_normal(-gradient)
        refinements += 1
    return solution, {
        'relative_normal_gradient': relative_gradient,
        'point_condition': point_condition, 'camera_condition': camera_condition,
        'refinements': refinements, 'workspace_bound_bytes': int(workspace),
    }


def schur_least_squares(fun, initial, *, camera_columns, point_limit, report, **options):
    """Specialize only the private TRF inner hook with per-solve statistics.

    The exact installed SciPy source hashes are checked by bundle_solver. Its
    files/globals are never modified. The private hook consumes only tuple[0];
    successful direct steps do not fabricate public LSMR convergence fields.
    """
    if (type(camera_columns) is not int or camera_columns <= 0 or camera_columns % 6
            or point_limit != len(initial)
            or options.get('tr_solver') != 'lsmr'
            or options.get('method', 'trf') != 'trf'
            or 'bounds' in options):
        raise ValueError('Schur requires the original unbounded camera/XYZ TRF layout')
    report.update(requested='schur', schur_calls=0, lsmr_calls=0,
                  schur_seconds=0., lsmr_seconds=0., fallback_reasons={},
                  max_relative_normal_gradient=0., max_camera_condition=0.,
                  max_point_condition=0., max_workspace_bound_bytes=0)
    reasons = Counter()
    limits = SchurLimits()

    def linear_step(operator, rhs, damp=0., **inner_options):
        started = perf_counter()
        try:
            if not isinstance(operator, bundle_solver.ScaledSparseOperator):
                raise UnsupportedSchur('unsupported_scaled_operator')
            if inner_options.get('x0') is not None:
                raise UnsupportedSchur('nonzero_linear_initial_state')
            if (operator.shape[0] > limits.max_rows or operator.shape[1] > limits.max_variables
                    or camera_columns > limits.max_camera_columns
                    or operator.matrix.nnz > limits.max_nnz):
                raise UnsupportedSchur('matrix_budget_exceeded')
            A = operator.matrix.multiply(operator.scale[None, :]).tocsr()
            value, certificate = solve_damped_image_blocks(A, rhs, damp, camera_columns, limits=limits)
            report['schur_calls'] += 1
            for source, target in (
                ('relative_normal_gradient', 'max_relative_normal_gradient'),
                ('camera_condition', 'max_camera_condition'),
                ('point_condition', 'max_point_condition'),
                ('workspace_bound_bytes', 'max_workspace_bound_bytes')):
                report[target] = max(report[target], certificate[source])
            return (value,)
        except (UnsupportedSchur, np.linalg.LinAlgError, FloatingPointError, MemoryError) as error:
            reason = str(error) if isinstance(error, UnsupportedSchur) else type(error).__name__
            reasons[reason] += 1
            report['fallback_reasons'] = dict(reasons)
        finally:
            report['schur_seconds'] += perf_counter()-started
        started = perf_counter()
        try:
            report['lsmr_calls'] += 1
            return lsmr(operator, rhs, damp=damp, **inner_options)
        finally:
            report['lsmr_seconds'] += perf_counter()-started

    solver = bundle_solver._specialized_solver(linear_step)
    if solver is bundle_solver.original_least_squares:
        report.update(effective='reference_lsmr', fallback_reasons={'unsupported_scipy_kernel': 1})
        return bundle_solver.least_squares(fun, initial, **options)
    result = solver(fun, initial, **options)
    report['effective'] = ('mixed_schur_lsmr' if report['lsmr_calls'] and report['schur_calls']
                           else 'schur' if report['schur_calls'] else 'reference_lsmr')
    return result
