"""Raw sparse derivatives for the original BA Rodrigues/world-XYZ chart.

This batches the chain rule in pose_observability._observation_jacobians.
Robust-loss weights and variable scaling belong exclusively to SciPy.
"""

from collections.abc import Callable

import numpy as np
from scipy.optimize._numdiff import approx_derivative, group_columns
from scipy.sparse import csr_matrix

from pose_observability import _right_jacobian


class ImageBundleJacobian:
    """Precompute sparse placement, then differentiate whole observation batches.

    Negative point/camera offsets denote fixed variables. Observations and active
    components must have exactly the same order as the supplied residual.
    """

    def __init__(
        self, *, residual: Callable, camera_poses: Callable,
        camera_indices: np.ndarray, camera_offsets: np.ndarray,
        point_indices: np.ndarray, fixed_points: np.ndarray,
        point_offset: int, point_limit: int, pixels: np.ndarray,
        component_mask: np.ndarray, matrix: np.ndarray, baseline: float,
        sparsity: csr_matrix,
    ) -> None:
        self.residual = residual
        self.camera_poses = camera_poses
        self.camera_indices = np.asarray(camera_indices, dtype=np.intp)
        self.camera_offsets = np.asarray(camera_offsets, dtype=np.intp)
        self.point_indices = np.asarray(point_indices, dtype=np.intp)
        self.fixed_points = np.asarray(fixed_points, dtype=float)
        self.point_offset = point_offset
        self.point_limit = point_limit
        self.pixels = np.asarray(pixels, dtype=float)
        self.mask = np.asarray(component_mask, dtype=bool)
        self.matrix = np.asarray(matrix, dtype=float)
        self.baseline = float(baseline)
        self.sparsity = sparsity
        self.groups = group_columns(sparsity)
        self.fallback_calls = 0
        self.fallback_reasons: dict[str, int] = {}

        # One block has [rotation(3), translation(3), world point(3)] columns.
        # Boolean indexing preserves observation/component-major residual order.
        pose_offsets = self.camera_offsets[self.camera_indices]
        point_offsets = np.where(self.point_indices >= 0,
                                 point_offset + 3 * self.point_indices, -1)
        columns = np.column_stack((pose_offsets[:, None] + np.arange(6),
                                   point_offsets[:, None] + np.arange(3)))
        valid = np.column_stack((np.repeat((pose_offsets >= 0)[:, None], 6, axis=1),
                                 np.repeat((point_offsets >= 0)[:, None], 3, axis=1)))
        active_columns = np.broadcast_to(columns[:, None, :],
                                         (len(columns), 3, 9))[self.mask]
        active_valid = np.broadcast_to(valid[:, None, :],
                                       (len(columns), 3, 9))[self.mask]
        rows = np.broadcast_to(np.arange(self.mask.sum())[:, None],
                               active_columns.shape)
        self.columns = active_columns[active_valid]
        row_counts = np.bincount(rows[active_valid], minlength=sparsity.shape[0])
        self.indptr = np.r_[0, np.cumsum(row_counts)]
        self.active_valid = active_valid

    def _numerical(self, x: np.ndarray, reason: str) -> csr_matrix:
        self.fallback_calls += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        # Match least_squares' default forward differences, relative step and
        # sparsity coloring; do not invent a derivative at a branch boundary.
        return approx_derivative(self.residual, x, method="2-point",
                                 sparsity=(self.sparsity, self.groups)).tocsr()

    def __call__(self, x: np.ndarray) -> csr_matrix:
        cameras = self.camera_poses(x)
        selected = cameras[self.camera_indices]
        points = self.fixed_points.copy()
        variable = self.point_indices >= 0
        points[variable] = x[self.point_offset:self.point_limit].reshape(-1, 3)[
            self.point_indices[variable]]
        rotation_t = selected[:, :3, :3].transpose(0, 2, 1)
        p = np.einsum("nij,nj->ni", rotation_t, points - selected[:, :3, 3])
        h = p @ self.matrix.T
        if not np.isfinite(p).all() or not np.isfinite(h).all():
            return self._numerical(x, "nonfinite_geometry")
        depth = p[:, 2]
        denominator = np.maximum(h[:, 2], 1e-9)
        error = h[:, :2] / denominator[:, None] - self.pixels

        # Conservative forward-step neighbourhood for branch crossings. The
        # sqrt(eps) step matches SciPy's default 2-point difference convention.
        margin = 8 * np.sqrt(np.finfo(float).eps) * (
            1 + np.linalg.norm(points, axis=1)
            + np.linalg.norm(selected[:, :3, 3], axis=1)
            + np.linalg.norm(p, axis=1) * (1 + np.linalg.norm(x[:self.point_offset])))
        visible = depth > 0
        if np.any(np.abs(depth) <= margin):
            return self._numerical(x, "cheirality_boundary")
        if np.any(visible & (np.abs(h[:, 2] - 1e-9)
                             <= margin * np.linalg.norm(self.matrix[2]))):
            return self._numerical(x, "homogeneous_clamp_boundary")
        if np.any(visible & self.mask[:, 2] & (np.abs(depth - 1e-9) <= margin)):
            return self._numerical(x, "stereo_depth_clamp_boundary")

        projection = np.broadcast_to(self.matrix[:2], (len(p), 2, 3)).copy()
        projection /= denominator[:, None, None]
        unclamped = h[:, 2] > 1e-9
        projection[unclamped] -= (
            h[unclamped, :2, None] * self.matrix[2]
            / denominator[unclamped, None, None] ** 2)
        clip_margin = np.sum(np.abs(projection), axis=2) * margin[:, None]
        if np.any(visible[:, None] & self.mask[:, :2]
                  & (np.abs(np.abs(error) - 1e4) <= clip_margin)):
            return self._numerical(x, "left_clip_boundary")

        pixel_jac = np.zeros((len(p), 3, 3))
        pixel_jac[:, :2] = projection * (np.abs(error) < 1e4)[:, :, None]
        pixel_jac[:, 2] = projection[:, 0]
        stereo_unclamped = depth > 1e-9
        pixel_jac[stereo_unclamped, 2, 2] += (
            self.matrix[0, 0] * self.baseline / depth[stereo_unclamped] ** 2)
        pixel_jac[~visible] = 0

        cross = np.zeros((len(p), 3, 3))
        cross[:, 0, 1], cross[:, 0, 2] = -p[:, 2], p[:, 1]
        cross[:, 1, 0], cross[:, 1, 2] = p[:, 2], -p[:, 0]
        cross[:, 2, 0], cross[:, 2, 1] = -p[:, 1], p[:, 0]
        right_jac = np.broadcast_to(np.eye(3), (len(cameras), 3, 3)).copy()
        for camera in np.flatnonzero(self.camera_offsets >= 0):
            offset = self.camera_offsets[camera]
            right_jac[camera] = _right_jacobian(x[offset:offset + 3])
        point_jac = pixel_jac @ rotation_t
        blocks = np.concatenate((pixel_jac @ cross @ right_jac[self.camera_indices],
                                 -point_jac, point_jac), axis=2)
        data = blocks[self.mask][self.active_valid]
        if not np.isfinite(data).all():
            return self._numerical(x, "nonfinite_derivative")
        # Camera columns precede point columns, so each row is already sorted.
        # Reuse the CSR structure without sorting COO triplets every iteration.
        return csr_matrix((data, self.columns, self.indptr), shape=self.sparsity.shape)
