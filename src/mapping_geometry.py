"""Image-only initialization, projection, triangulation and geometric pose checks."""

import cv2 as cv
import numpy as np


def project(points, pose, matrix):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    homogeneous = camera @ matrix.T
    return homogeneous[:, :2] / np.maximum(homogeneous[:, 2:], 1e-9), camera[:, 2]


def match_descriptors(first, second, ratio=0.7):
    if first is None or second is None or len(first) < 2 or len(second) < 2:
        return np.empty((0, 2), int)
    matcher = cv.BFMatcher(cv.NORM_HAMMING if first.dtype == np.uint8 else cv.NORM_L2)

    def matches(a, b):
        return {
            p[0].queryIdx: p[0].trainIdx
            for p in matcher.knnMatch(a, b, k=2)
            if len(p) == 2 and p[0].distance < ratio * p[1].distance
        }

    forward, backward = matches(first, second), matches(second, first)
    return np.array(
        [(i, j) for i, j in forward.items() if backward.get(j) == i], int
    ).reshape(-1, 2)


def triangulate(
    first_pixels,
    second_pixels,
    first_pose,
    second_pose,
    matrix,
    min_angle=1.0,
    max_error=2.0,
):
    first_pixels = np.asarray(first_pixels, np.float64)
    second_pixels = np.asarray(second_pixels, np.float64)
    n = len(first_pixels)
    if not n:
        return np.empty((0, 3)), np.empty(0, int)
    a, b = np.linalg.inv(first_pose)[:3], np.linalg.inv(second_pose)[:3]
    homogeneous = cv.triangulatePoints(
        matrix @ a, matrix @ b, first_pixels.T, second_pixels.T
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        points = (homogeneous[:3] / homogeneous[3]).T
    pred1, z1 = project(points, first_pose, matrix)
    pred2, z2 = project(points, second_pose, matrix)
    ray1, ray2 = points - first_pose[:3, 3], points - second_pose[:3, 3]
    angles = np.degrees(
        np.arccos(
            np.clip(
                np.sum(ray1 * ray2, axis=1)
                / np.maximum(
                    np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1), 1e-12
                ),
                -1,
                1,
            )
        )
    )
    valid = (
        np.isfinite(points).all(axis=1)
        & (z1 > 0)
        & (z2 > 0)
        & (angles >= min_angle)
        & (np.linalg.norm(pred1 - first_pixels, axis=1) <= max_error)
        & (np.linalg.norm(pred2 - second_pixels, axis=1) <= max_error)
    )
    ids = np.flatnonzero(valid)
    return points[ids], ids


def coverage(pixels, size):
    return (
        len(np.unique(np.clip((pixels / np.array(size) * 3).astype(int), 0, 2), axis=0))
        if len(pixels)
        else 0
    )


def right_pixel(left_u, depth, focal_length, baseline, disparity_offset=0.0):
    """Rectified right projection, including differing camera principal points."""
    return left_u - focal_length*baseline/np.maximum(depth, 1e-9) - disparity_offset


def refine_stereo_map_pose(solution, points, pixels, measured_right, matrix, baseline,
                           size, min_inliers=15, disparity_offset=0.0, min_ratio=.25):
    """Verify a left-image PnP hypothesis against current stereo observations."""
    from scipy.optimize import least_squares

    pose, ids, _ = solution
    world, observed, right = points[ids], pixels[ids], measured_right[ids]
    available = np.isfinite(right)
    report = {"stereo_observations": int(available.sum()), "stereo_refinement_applied": False}
    if available.sum() < min_inliers or coverage(observed[available], size) < 3:
        return solution, {**report, "stereo_verification": "insufficient_current_depth_support"}
    inverse = np.linalg.inv(pose)
    initial = np.r_[cv.Rodrigues(inverse[:3, :3])[0].ravel(), inverse[:3, 3]]

    def errors(value):
        camera = world @ cv.Rodrigues(value[:3])[0].T + value[3:]
        homogeneous = camera @ matrix.T
        predicted = homogeneous[:, :2]/np.maximum(homogeneous[:, 2:], 1e-9)
        left_error = predicted-observed
        right_error = right_pixel(predicted[:, 0], camera[:, 2], matrix[0, 0],
                                  baseline, disparity_offset)-right
        left_error[camera[:, 2] <= 0] = 1e4
        right_error[camera[:, 2] <= 0] = 1e4
        return left_error, right_error, camera[:, 2]

    def residual(value):
        left_error, right_error, _ = errors(value)
        return np.clip(np.r_[left_error.ravel(), right_error[available]], -1e4, 1e4)

    def objective(value):
        r = residual(value);a = np.abs(r)
        return float(np.sum(np.where(a <= 2., .5*r*r, 2.*(a-1.))))

    before = objective(initial)
    solved = least_squares(residual, initial, loss="huber", f_scale=2., max_nfev=20)
    if not np.isfinite(solved.x).all():
        return None, {**report, "pose_rejection_reason": "nonfinite_stereo_refinement"}
    after = objective(solved.x)
    value = solved.x if np.isfinite(after) and after < before else initial
    left_error, right_error, depth = errors(value)
    left_norm = np.linalg.norm(left_error, axis=1)
    valid = (depth > 0) & (left_norm <= 2.) & (~available | (np.abs(right_error) <= 2.))
    stereo_valid = valid & available
    report.update(
        stereo_refinement_applied=bool(after < before),
        stereo_initial_cost=before, stereo_final_cost=objective(value),
        stereo_consistent_inliers=int(stereo_valid.sum()),
        stereo_rejected_inliers=int((available & ~valid).sum()),
    )
    if (valid.sum() < min_inliers or valid.sum()/len(points) < min_ratio
            or stereo_valid.sum() < min_inliers
            or coverage(observed[stereo_valid], size) < 3
            or np.median(left_norm[valid]) > 1.5
            or np.median(np.abs(right_error[stereo_valid])) > 1.5):
        return None, {**report, "pose_rejection_reason": "stereo_map_inconsistency"}
    refined = np.eye(4)
    refined[:3, :3] = cv.Rodrigues(value[:3])[0].T
    refined[:3, 3] = -refined[:3, :3] @ value[3:]
    return (refined, ids[valid], float(np.median(left_norm[valid]))), {
        **report, "stereo_verification": "current_right_reprojection"}


def initialize_monocular(first, second, matrix, size):
    if len(first) < 50:
        return None
    essential, mask = cv.findEssentialMat(
        first, second, matrix, method=cv.RANSAC, prob=0.999, threshold=1.0
    )
    _, hmask = cv.findHomography(first, second, cv.RANSAC, 2.0)
    if essential is None or essential.shape != (3, 3) or mask is None:
        return None
    essential_support = int(np.count_nonzero(mask))
    # A dominant planar/rotation explanation cannot establish reliable depth.
    if hmask is not None and np.count_nonzero(hmask) >= 0.9 * essential_support:
        return None
    count, r, t, mask = cv.recoverPose(essential, first, second, matrix, mask=mask)
    if count < 50:
        return None
    pose = np.eye(4)
    pose[:3, :3] = r.T
    pose[:3, 3] = (-r.T @ t).ravel()
    points, ids = triangulate(first, second, np.eye(4), pose, matrix, min_angle=1.5)
    ids = ids[mask.ravel()[ids] != 0]
    points, _ = triangulate(
        first[ids], second[ids], np.eye(4), pose, matrix, min_angle=1.5
    )
    # Enough well-conditioned depth must explain the original matched support,
    # rather than accepting a tiny near-point subset of predominantly weak geometry.
    if (
        len(points) != len(ids)
        or len(ids) < max(50, int(0.35 * len(first)))
        or coverage(second[ids], size) < 4
    ):
        return None
    return pose, points, ids


def kinematic_consensus(points, pixels, matrix, size, min_inliers, primary, bound,
                        minority=False):
    """Return a second, kinematically plausible consensus when the first is not.

    ``bound`` is ``(reference_pose, limit_m)`` in the same convention as the
    returned pose. Only when the primary camera centre deviates from the
    reference by more than ``limit_m`` is one prior-free RANSAC run on the rows
    outside the primary consensus. The alternative must pass every original
    acceptance gate, keep the original inlier ratio relative to ALL rows, and
    lie within the bound itself. The reference never enters any fit.

    ``minority=True`` (only reached after the primary is already kinematically
    implausible) waives the 25% inlier-ratio rules, which assume unstructured
    outliers, and runs 2000 RANSAC iterations so a static minority can be
    sampled. Minimum inlier count, spatial coverage, reprojection, cheirality
    and the kinematic bound itself still apply.
    """
    reference, limit = bound[:2]
    minority = minority or (len(bound) > 2 and bool(bound[2]))
    reference = np.asarray(reference, float)
    pose, ids, _ = primary
    deviation = float(np.linalg.norm(pose[:3, 3] - reference[:3, 3]))
    report = {"limit_m": float(limit), "primary_deviation_m": deviation,
              "primary_inliers": int(len(ids)), "triggered": deviation > limit,
              "selected": False}
    if deviation <= limit:
        return primary, report
    remaining = np.setdiff1d(np.arange(len(points)), np.asarray(ids, int))
    report["remaining_rows"] = int(len(remaining))
    if len(remaining) < min_inliers:
        report["reason"] = "insufficient_remaining_rows"
        return primary, report
    alternative_diagnostics = {}
    try:
        alternative = _estimate_pose_hypothesis(
            points[remaining], pixels[remaining], matrix, size, min_inliers,
            diagnostics=alternative_diagnostics,
            **({"min_ratio": 0.0, "iterations": 2000} if minority else {}))
    except cv.error:
        alternative = None
    if alternative is None:
        report["reason"] = alternative_diagnostics.get(
            "pose_rejection_reason", "alternative_solver_failed")
        return primary, report
    alternative_pose, local_ids, error = alternative
    alternative_ids = remaining[local_ids]
    alternative_deviation = float(np.linalg.norm(alternative_pose[:3, 3] - reference[:3, 3]))
    report.update(alternative_inliers=int(len(alternative_ids)),
                  alternative_deviation_m=alternative_deviation)
    if not minority and len(alternative_ids) / len(points) < 0.25:
        report["reason"] = "alternative_insufficient_inlier_ratio"
        return primary, report
    if alternative_deviation > limit:
        report["reason"] = "alternative_also_implausible"
        return primary, report
    report.update(selected=True, reason="kinematically_plausible_alternative")
    return (alternative_pose, alternative_ids, error), report


def estimate_pose(
    points, pixels, matrix, size, min_inliers=15, initial_pose=None, diagnostics=None,
    kinematic_bound=None, min_ratio=.25,
):
    """Keep a geometrically validated seeded pose; retry independently on failure.

    A motion prior cannot suppress otherwise valid correspondence geometry.
    Both hypotheses use the same support, cheirality and reprojection checks.
    Selecting independent PnP unconditionally introduced monocular scale drift
    in complete sequence tests, so valid seeded estimates are preserved.
    The optional ``kinematic_bound`` applies :func:`kinematic_consensus`.
    """
    diagnostics = diagnostics if diagnostics is not None else {}
    if kinematic_bound is not None:
        result = estimate_pose(points, pixels, matrix, size, min_inliers,
                               initial_pose, diagnostics)
        if result is not None:
            result, report = kinematic_consensus(
                np.asarray(points, float), np.asarray(pixels, float), matrix, size,
                min_inliers, result, kinematic_bound)
            diagnostics["kinematic_consensus"] = report
        return result
    seeded_diagnostics = {}
    if initial_pose is not None:
        seeded = None
        if np.shape(initial_pose) != (4, 4) or not np.isfinite(initial_pose).all():
            seeded_diagnostics["pose_rejection_reason"] = "invalid_motion_prior"
        else:
            try:
                seeded = _estimate_pose_hypothesis(
                    points,
                    pixels,
                    matrix,
                    size,
                    min_inliers,
                    initial_pose,
                    seeded_diagnostics,
                    **({} if min_ratio == .25 else {"min_ratio": min_ratio}),
                )
            except (cv.error, np.linalg.LinAlgError):
                seeded_diagnostics["pose_rejection_reason"] = "seeded_solver_failed"
        if seeded is not None:
            diagnostics.update(seeded_diagnostics, pnp_method="iterative_ransac")
            diagnostics.pop("pose_rejection_reason", None)
            return seeded
    independent_diagnostics = {}
    try:
        independent = _estimate_pose_hypothesis(
            points,
            pixels,
            matrix,
            size,
            min_inliers,
            diagnostics=independent_diagnostics,
            **({} if min_ratio == .25 else {"min_ratio": min_ratio}),
        )
    except cv.error:
        independent = None
        independent_diagnostics["pose_rejection_reason"] = "independent_solver_failed"
    diagnostics.update(independent_diagnostics, pnp_method="epnp_ransac")
    if initial_pose is not None:
        diagnostics["seeded_rejection_reason"] = seeded_diagnostics.get(
            "pose_rejection_reason"
        )
    if independent is not None:
        diagnostics.pop("pose_rejection_reason", None)
    return independent


def _estimate_pose_hypothesis(
    points, pixels, matrix, size, min_inliers=15, initial_pose=None, diagnostics=None,
    *, min_ratio=0.25, iterations=200,
):
    diagnostics = diagnostics if diagnostics is not None else {}
    if len(points) < min_inliers:
        diagnostics["pose_rejection_reason"] = "insufficient_correspondences"
        return None
    arguments = {}
    if initial_pose is not None:
        inverse = np.linalg.inv(initial_pose)
        arguments = {
            "rvec": cv.Rodrigues(inverse[:3, :3])[0],
            "tvec": inverse[:3, 3].reshape(3, 1),
            "useExtrinsicGuess": True,
        }
    ok, rv, tv, inliers = cv.solvePnPRansac(
        np.asarray(points, np.float64),
        np.asarray(pixels, np.float64),
        matrix,
        None,
        iterationsCount=iterations,
        reprojectionError=2.0,
        confidence=0.995,
        flags=cv.SOLVEPNP_ITERATIVE if initial_pose is not None else cv.SOLVEPNP_EPNP,
        **arguments
    )
    if (
        not ok
        or inliers is None
        or len(inliers) < min_inliers
        or len(inliers) / len(points) < min_ratio
    ):
        diagnostics.update(
            candidate_inliers=0 if inliers is None else len(inliers),
            pose_rejection_reason=(
                "ransac_failed" if not ok else "insufficient_inlier_support"
            ),
        )
        return None
    ids = inliers.ravel()
    rv, tv = cv.solvePnPRefineLM(
        points[ids].astype(float), pixels[ids].astype(float), matrix, None, rv, tv
    )
    pose = np.eye(4)
    pose[:3, :3] = cv.Rodrigues(rv)[0].T
    pose[:3, 3] = (-pose[:3, :3] @ tv).ravel()
    predicted, depth = project(points[ids], pose, matrix)
    error = np.linalg.norm(predicted - pixels[ids], axis=1)
    diagnostics.update(
        candidate_inliers=len(ids),
        candidate_inlier_ratio=len(ids) / len(points),
        candidate_median_reprojection_px=float(np.median(error)),
        candidate_feature_cells=coverage(pixels[ids], size),
    )
    if (
        not np.isfinite(pose).all()
        or np.any(depth <= 0)
        or np.median(error) > 1.5
        or coverage(pixels[ids], size) < 3
    ):
        diagnostics["pose_rejection_reason"] = (
            "invalid_pose"
            if not np.isfinite(pose).all()
            else (
                "negative_depth"
                if np.any(depth <= 0)
                else (
                    "reprojection_error"
                    if np.median(error) > 1.5
                    else "insufficient_spatial_support"
                )
            )
        )
        return None
    return pose, ids, float(np.median(error))


def _refine_supported_pose_seed(points, pixels, matrix, size, min_inliers, seed, min_ratio=.25):
    """Fit image-supported seed inliers without a new RANSAC consensus switch.

    The seed only selects a hypothesis. Reverse-camera 3D measurements supply
    the independent fit, using the same pixel/support/coverage gates as PnP.
    Each input row is counted once; callers supply physical correspondences.
    """
    if len(points) < min_inliers:
        return None
    predicted, depth = project(points, seed, matrix)
    residual = np.linalg.norm(predicted - pixels, axis=1)
    ids = np.flatnonzero(np.isfinite(residual) & (residual <= 2.) & (depth > 0))
    if (len(ids) < min_inliers or len(ids) / len(points) < min_ratio
            or coverage(pixels[ids], size) < 3):
        return None
    camera = np.linalg.inv(seed)
    rv, tv = cv.solvePnPRefineLM(
        points[ids].astype(float), pixels[ids].astype(float), matrix, None,
        cv.Rodrigues(camera[:3, :3])[0], camera[:3, 3].reshape(3, 1))
    pose = np.eye(4)
    pose[:3, :3] = cv.Rodrigues(rv)[0].T
    pose[:3, 3] = (-pose[:3, :3] @ tv).ravel()
    predicted, depth = project(points[ids], pose, matrix)
    error = float(np.median(np.linalg.norm(predicted - pixels[ids], axis=1)))
    if not np.isfinite(pose).all() or np.any(depth <= 0) or not np.isfinite(error) or error > 1.5:
        return None
    return pose, ids, error


def estimate_stereo_reference(
    source, target, matrix, min_inliers=15, initial_pose=None, matcher=None,
    *, capture_rows=False, kinematic_bound=None,
):
    """Frame tracking with the map tracker's PnP checks, never a loop constraint.

    Source stereo supplies metric 3D; target image observations suffice. When
    target stereo also yields an accepted reverse pose, contradictory estimates
    are rejected. Loop verification has its own stricter mandatory reverse checks.

    With ``kinematic_bound`` a kinematically plausible alternative forward
    consensus replaces the primary only if the alternative passes the complete
    reverse verification and its final refined measurement stays in bound;
    otherwise the primary is verified exactly as without the bound.
    """
    pairs = (matcher or match_descriptors)(source.descriptors, target.descriptors)
    if not len(pairs):
        return None
    if kinematic_bound is None:
        return _stereo_reference_from_pairs(
            source, target, matrix, min_inliers, initial_pose, pairs, capture_rows)
    a, b = pairs.T
    available = np.isfinite(source.points[a]).all(axis=1)
    points = source.points[a[available]]
    pixels = target.pixels[b[available]]
    primary = estimate_pose(points, pixels, matrix, target.image_size, min_inliers,
                            initial_pose=initial_pose)
    if primary is None:
        return None
    candidate, report = kinematic_consensus(
        np.asarray(points, float), np.asarray(pixels, float), matrix, target.image_size,
        min_inliers, primary, kinematic_bound)
    if report["selected"]:
        result = _stereo_reference_from_pairs(
            source, target, matrix, min_inliers, initial_pose, pairs, capture_rows,
            forward=candidate, minority=len(kinematic_bound) > 2 and bool(kinematic_bound[2]))
        reference, limit = kinematic_bound[:2]
        final_deviation = (None if result is None else float(np.linalg.norm(
            result["measurement"][:3, 3] - np.asarray(reference, float)[:3, 3])))
        if result is not None and result["reverse_checked"] and final_deviation <= limit:
            result["kinematic_consensus"] = {**report, "final_deviation_m": final_deviation}
            return result
        report = {**report, "selected": False, "reason": "alternative_failed_downstream",
                  "alternative_final_deviation_m": final_deviation}
    result = _stereo_reference_from_pairs(
        source, target, matrix, min_inliers, initial_pose, pairs, capture_rows,
        forward=primary)
    if result is not None:
        result["kinematic_consensus"] = report
    return result


def _stereo_reference_from_pairs(
    source, target, matrix, min_inliers, initial_pose, pairs, capture_rows, forward=None,
    minority=False,
):
    # minority=True only for an already selected kinematic minority forward
    # candidate: its reverse verification may also be a minority of rows.
    ratio = {"min_ratio": 0.0} if minority else {}
    a, b = pairs.T
    available = np.isfinite(source.points[a]).all(axis=1)
    a_source, b_target = a[available], b[available]
    result = forward if forward is not None else estimate_pose(
        source.points[a_source],
        target.pixels[b_target],
        matrix,
        target.image_size,
        min_inliers,
        initial_pose=initial_pose,
    )
    if result is None:
        return None
    measurement, valid, error = result
    reverse_available = np.isfinite(target.points[b]).all(axis=1)
    reverse = estimate_pose(
        target.points[b[reverse_available]],
        source.pixels[a[reverse_available]],
        matrix,
        source.image_size,
        min_inliers,
        initial_pose=np.linalg.inv(measurement),
        **ratio,
    )
    reverse_translation = reverse_rotation = None
    refinement = None
    if reverse is not None:
        consistency = reverse[0] @ measurement
        reverse_translation = float(np.linalg.norm(consistency[:3, 3]))
        reverse_rotation = float(
            np.degrees(np.linalg.norm(cv.Rodrigues(consistency[:3, :3])[0]))
        )
        reverse_recovery = None
        if reverse_translation > 0.5 or reverse_rotation > 1.5:
            # RANSAC can switch to a different reverse consensus even when
            # initialized with the forward inverse. Retry that image-supported
            # hypothesis with an independent reverse LM fit, not an imposed
            # inverse transform. Keep the original forward/reverse thresholds.
            initial_translation, initial_rotation = reverse_translation, reverse_rotation
            try:
                supported_reverse = _refine_supported_pose_seed(
                    target.points[b[reverse_available]], source.pixels[a[reverse_available]],
                    matrix, source.image_size, min_inliers, np.linalg.inv(measurement), **ratio)
            except (cv.error, np.linalg.LinAlgError, ValueError):
                supported_reverse = None
            if supported_reverse is None:
                return None
            consistency = supported_reverse[0] @ measurement
            reverse_translation = float(np.linalg.norm(consistency[:3, 3]))
            reverse_rotation = float(np.degrees(np.linalg.norm(cv.Rodrigues(consistency[:3, :3])[0])))
            if reverse_translation > 0.5 or reverse_rotation > 1.5:
                return None
            reverse = supported_reverse
            reverse_recovery = {
                "method": "image_supported_reverse_seed_refinement",
                "initial_translation_error_m": initial_translation,
                "initial_rotation_error_deg": initial_rotation,
                "reverse_inliers": len(reverse[1]),
                "reverse_available": int(reverse_available.sum()),
                "reverse_median_reprojection_px": reverse[2],
                "translation_error_m": reverse_translation,
                "rotation_error_deg": reverse_rotation,
            }
        reverse_a = a[reverse_available][reverse[1]]
        reverse_b = b[reverse_available][reverse[1]]
        measurement, refinement = refine_bidirectional_stereo(
            measurement, source.points[a_source[valid]], target.pixels[b_target[valid]],
            target.points[reverse_b], source.pixels[reverse_a], matrix,
        )
        if reverse_recovery is not None:
            refinement = {**(refinement or {}), "reverse_consensus_recovery": reverse_recovery}
        predicted, _ = project(source.points[a_source[valid]], measurement, matrix)
        error = float(np.median(np.linalg.norm(predicted-target.pixels[b_target[valid]], axis=1)))
    result = {
        "measurement": measurement,
        "matches": len(a_source),
        "inliers": len(valid),
        "median_reprojection_px": error,
        "reverse_checked": reverse is not None,
        "reverse_translation_error_m": reverse_translation,
        "reverse_rotation_error_deg": reverse_rotation,
        "target_features": b_target[valid].tolist(),
        "bidirectional_refinement": refinement,
    }
    if capture_rows:
        # Keep the original matching-pool row numbers so downstream diagnostics
        # can distinguish actual solver membership from reconstructed support.
        # This branch is opt-in and does not participate in pose estimation.
        forward_rows = np.flatnonzero(available)[valid]
        reverse_rows = (
            np.flatnonzero(reverse_available)[reverse[1]]
            if reverse is not None else np.empty(0, dtype=np.int64)
        )

        def owned_pairs(rows):
            owned = np.array(pairs[np.asarray(rows, dtype=np.int64)],
                             dtype=np.int64, copy=True).reshape(-1, 2)
            owned.setflags(write=False)
            return owned

        reverse_measurement = (
            np.array(reverse[0], dtype=np.float64, copy=True)
            if reverse is not None else None
        )
        if reverse_measurement is not None:
            reverse_measurement.setflags(write=False)

        result["training_rows"] = {
            "schema": "stereo_reference_training_rows_v1",
            "fit_pairs": owned_pairs(np.arange(len(pairs), dtype=np.int64)),
            "forward_available_pairs": owned_pairs(np.flatnonzero(available)),
            "forward_fit_row_indices": np.array(forward_rows, dtype=np.int64, copy=True),
            "forward_inlier_pairs": owned_pairs(forward_rows),
            "reverse_available_pairs": owned_pairs(np.flatnonzero(reverse_available)),
            "reverse_fit_row_indices": np.array(reverse_rows, dtype=np.int64, copy=True),
            "reverse_inlier_pairs": owned_pairs(reverse_rows),
            "reverse_status": "verified" if reverse is not None else "unavailable",
            # The independent reverse hypothesis is captured before the
            # existing bidirectional pose-only refinement mutates the forward
            # estimate.  Opt-in downstream diagnostics may compare against
            # this proof pose without changing the default estimator path.
            "reverse_measurement": reverse_measurement,
            "refinement_attempted": bool(reverse is not None),
            "refinement_applied": bool(refinement and refinement.get("applied")),
        }
        result["training_rows"]["forward_fit_row_indices"].setflags(write=False)
        result["training_rows"]["reverse_fit_row_indices"].setflags(write=False)
    return result


def refine_bidirectional_stereo(pose, source_points, target_pixels, target_points, source_pixels, matrix):
    """Refine one relative pose using independently verified observations in both views."""
    from scipy.optimize import least_squares

    initial = np.r_[cv.Rodrigues(pose[:3, :3])[0].ravel(), pose[:3, 3]]

    def unpack(value):
        camera = np.eye(4)
        camera[:3, :3] = cv.Rodrigues(value[:3])[0]
        camera[:3, 3] = value[3:]
        return camera

    def errors(camera):
        first, z1 = project(source_points, camera, matrix)
        second, z2 = project(target_points, np.linalg.inv(camera), matrix)
        first -= target_pixels
        second -= source_pixels
        first[z1 <= 0] = 1e4
        second[z2 <= 0] = 1e4
        return first, second, z1, z2

    def residual(value):
        first, second, _, _ = errors(unpack(value))
        return np.clip(np.r_[first.ravel(), second.ravel()], -1e4, 1e4)

    def objective(value):
        r = residual(value);a = np.abs(r)
        return float(np.sum(np.where(a <= 1.5, .5*r*r, 1.5*(a-.75))))

    before = objective(initial)
    solved = least_squares(residual, initial, loss='huber', f_scale=1.5, max_nfev=20)
    report = {'applied': False, 'initial_cost': before, 'final_cost': objective(solved.x),
              'forward_observations': len(source_points), 'reverse_observations': len(target_points)}
    if not np.isfinite(solved.x).all() or not report['final_cost'] < before:
        return pose, report
    candidate = unpack(solved.x)
    first, second, z1, z2 = errors(candidate)
    if (np.any(z1 <= 0) or np.any(z2 <= 0) or
            np.median(np.linalg.norm(first, axis=1)) > 1.5 or
            np.median(np.linalg.norm(second, axis=1)) > 1.5):
        return pose, report
    report['applied'] = True
    return candidate, report


def estimate_stereo_reference_with_verified_retry(
    source, target, matrix, min_inliers=15, initial_pose=None, matcher=None,
    *, fallback_matcher=None, capture_rows=False, kinematic_bound=None,
):
    """Keep strong original geometry; retry only accepted one-way proposals.

    Callers must supply a full physical match pool with no reserved holdout.
    The retry is independent of the first pose/prior and must pass the existing
    metric PnP and reverse-consistency gates. Failed retries preserve behavior.
    """
    bound = {} if kinematic_bound is None else {'kinematic_bound': kinematic_bound}
    original = estimate_stereo_reference(
        source, target, matrix, min_inliers, initial_pose, matcher,
        capture_rows=capture_rows, **bound)
    if (fallback_matcher is None or original is None
            or original.get('reverse_checked', False)):
        return original
    try:
        candidate = estimate_stereo_reference(
            source, target, matrix, min_inliers, initial_pose=None,
            matcher=fallback_matcher, capture_rows=capture_rows, **bound)
    except (cv.error, ValueError, np.linalg.LinAlgError):
        candidate = None
    if candidate is None or not candidate.get('reverse_checked', False):
        return original
    candidate = dict(candidate)
    candidate['verified_appearance_retry'] = {
        'applied': True, 'trigger': 'original_forward_only',
        'original_reverse_checked': False,
        'replacement_reverse_checked': True,
        'initial_pose_reused': False,
        'held_out_arbitration_claim': False,
    }
    return candidate
