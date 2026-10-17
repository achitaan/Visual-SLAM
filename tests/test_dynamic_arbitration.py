import numpy as np
import pytest

from mapping_geometry import estimate_pose, kinematic_consensus, project
from shared_slam import MappingConfig
from stereo_pose_arbitration import SupportedStereoHoldout, arbitrate_stereo_pose

K = np.array([[718.856, 0, 607.1928], [0, 718.856, 185.2157], [0, 0, 1.]])
SIZE = (1241, 376)


def _pose(z):
    pose = np.eye(4)
    pose[2, 3] = z
    return pose


def _scene(rng, static=60, moving=140, forward=2.6, comoving=0.25):
    """Static world plus a dense near object moving with the camera.

    The object points are expressed in the source camera; after the camera moves
    ``forward`` metres the object has moved ``forward - comoving`` metres too, so
    its image barely changes: a PnP on it reports ``comoving`` metres of motion.
    """
    world = np.c_[rng.uniform(-30, 30, static), rng.uniform(-3, 2, static), rng.uniform(15, 80, static)]
    car = np.c_[rng.uniform(-5, -2, moving), rng.uniform(-1, 1, moving), rng.uniform(6, 10, moving)]
    target = _pose(forward)
    static_pixels, _ = project(world, target, K)
    car_pixels, _ = project(car, _pose(comoving), K)
    points = np.r_[world, car]
    pixels = np.r_[static_pixels, car_pixels] + rng.normal(0, .2, (static+moving, 2))
    keep = (pixels[:, 0] > 5) & (pixels[:, 0] < SIZE[0]-5) & (pixels[:, 1] > 5) & (pixels[:, 1] < SIZE[1]-5)
    return points[keep], pixels[keep], target


def test_comoving_majority_wins_without_bound_and_is_rejected_with_bound():
    rng = np.random.default_rng(3)
    cv_seed = 0
    import cv2 as cv
    cv.setRNGSeed(cv_seed)
    points, pixels, truth = _scene(rng)
    plain = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(.25))
    assert plain is not None and abs(plain[0][2, 3] - .25) < .1
    cv.setRNGSeed(cv_seed)
    diagnostics = {}
    bounded = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(.25),
                            diagnostics=diagnostics, kinematic_bound=(_pose(2.55), .5))
    report = diagnostics["kinematic_consensus"]
    assert report["triggered"] and report["selected"]
    assert np.linalg.norm(bounded[0][:3, 3] - truth[:3, 3]) < .1
    assert set(bounded[1]).isdisjoint(set(plain[1]))


def test_bound_is_inert_when_primary_is_plausible():
    rng = np.random.default_rng(4)
    points, pixels, truth = _scene(rng, static=150, moving=0)
    import cv2 as cv
    cv.setRNGSeed(0)
    plain = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(2.5))
    cv.setRNGSeed(0)
    diagnostics = {}
    bounded = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(2.5),
                            diagnostics=diagnostics, kinematic_bound=(_pose(2.5), .5))
    assert not diagnostics["kinematic_consensus"]["triggered"]
    np.testing.assert_array_equal(plain[0], bounded[0])
    np.testing.assert_array_equal(plain[1], bounded[1])


def test_primary_kept_when_alternative_is_also_implausible_or_absent():
    rng = np.random.default_rng(5)
    points, pixels, _ = _scene(rng, static=0, moving=150)
    primary = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(.25))
    kept, report = kinematic_consensus(points, pixels, K, SIZE, 15, primary, (_pose(2.6), .5))
    assert kept is primary and report["triggered"] and not report["selected"]


def test_alternative_needs_quarter_of_all_rows():
    rng = np.random.default_rng(6)
    points, pixels, _ = _scene(rng, static=30, moving=170)
    primary = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(.25))
    kept, report = kinematic_consensus(points, pixels, K, SIZE, 15, primary, (_pose(2.6), .5))
    assert kept is primary
    assert report.get("reason") in ("alternative_insufficient_inlier_ratio", "insufficient_inlier_support",
                                    "insufficient_remaining_rows")


def _holdout(n, rng):
    depth = rng.uniform(8, 40, n)
    points = np.c_[rng.uniform(-.6, .6, n)*depth, rng.uniform(-.2, .2, n)*depth, depth]
    left, _ = project(points, np.eye(4), K)
    baseline = .537
    right = left[:, 0] - K[0, 0]*baseline/points[:, 2]
    noise = rng.normal(0, .3, (n, 3))
    return SupportedStereoHoldout(points=points, left=left+noise[:, :2], right_u=right+noise[:, 2],
                                  source_ids=np.arange(n), target_ids=np.arange(n),
                                  landmark_ids=np.full(n, -1), provenance='immutable_supported_extraction',
                                  source_frame=0, calibration_identity='k'), baseline


def test_paired_test_keeps_map_on_statistical_tie_but_accepts_clear_improvement():
    rng = np.random.default_rng(7)
    evidence, baseline = _holdout(120, rng)
    assert np.all(evidence.right_u >= 0) and np.all(evidence.left >= 0)
    # Map pose: tiny perturbation; independent: identity. Independent is
    # strictly cheaper only by a sliver of noise.
    tie = _pose(1e-4)
    base = arbitrate_stereo_pose(tie, np.eye(4), evidence, K, baseline, SIZE,
                                 calibration_identity='k', independent_training_verified=True,
                                 map_holdout_excluded=True, independent_fit_source_ids=[10_000],
                                 independent_fit_target_ids=[10_000], map_fit_target_ids=[10_001],
                                 map_fit_landmark_ids=[10_002])
    paired = arbitrate_stereo_pose(tie, np.eye(4), evidence, K, baseline, SIZE,
                                   calibration_identity='k', independent_training_verified=True,
                                   map_holdout_excluded=True, independent_fit_source_ids=[10_000],
                                   independent_fit_target_ids=[10_000], map_fit_target_ids=[10_001],
                                   map_fit_landmark_ids=[10_002], paired_z=2.)
    assert base['choice'] == 'independent'
    if base['choice'] == 'independent':
        assert paired['choice'] == 'map'
        assert paired['reason'] == 'paired_improvement_not_significant'
        assert abs(paired['paired']['z']) < 2
    else:
        assert paired['choice'] == base['choice'] and paired['reason'] == base['reason']
    assert base['map'] is not None and paired['paired']['rows'] == 120
    clear = _pose(.25)
    accepted = arbitrate_stereo_pose(clear, np.eye(4), evidence, K, baseline, SIZE,
                                     calibration_identity='k', independent_training_verified=True,
                                     map_holdout_excluded=True, independent_fit_source_ids=[10_000],
                                     independent_fit_target_ids=[10_000], map_fit_target_ids=[10_001],
                                     map_fit_landmark_ids=[10_002], paired_z=2.)
    assert accepted['choice'] == 'independent' and accepted['paired']['z'] > 2


def test_paired_statistic_matches_mean_cost_difference():
    rng = np.random.default_rng(8)
    evidence, baseline = _holdout(80, rng)
    report = arbitrate_stereo_pose(_pose(.1), np.eye(4), evidence, K, baseline, SIZE,
                                   calibration_identity='k', independent_training_verified=True,
                                   map_holdout_excluded=True, independent_fit_source_ids=[10_000],
                                   independent_fit_target_ids=[10_000], map_fit_target_ids=[10_001],
                                   map_fit_landmark_ids=[10_002], paired_diagnostics=True)
    # Component mean cost times three components equals the per-row mean.
    expected = 3*(report['map']['cost'] - report['independent']['cost'])
    assert report['paired']['mean_improvement'] == pytest.approx(expected, rel=1e-12)
    assert report['paired']['required_z'] is None


def test_defaults_do_not_change_arbitration_report():
    rng = np.random.default_rng(9)
    evidence, baseline = _holdout(60, rng)
    args = (_pose(.05), np.eye(4), evidence, K, baseline, SIZE)
    kwargs = dict(calibration_identity='k', independent_training_verified=True,
                  map_holdout_excluded=True, independent_fit_source_ids=[10_000],
                  independent_fit_target_ids=[10_000], map_fit_target_ids=[10_001],
                  map_fit_landmark_ids=[10_002])
    report = arbitrate_stereo_pose(*args, **kwargs)
    assert 'paired' not in report


@pytest.mark.parametrize('value', [0, -1., float('nan'), True])
def test_invalid_paired_z_rejected(value):
    rng = np.random.default_rng(10)
    evidence, baseline = _holdout(20, rng)
    with pytest.raises(ValueError):
        arbitrate_stereo_pose(np.eye(4), np.eye(4), evidence, K, baseline, SIZE, paired_z=value)
    with pytest.raises(ValueError):
        MappingConfig(stereo_pose_arbitration=True, stereo_arbitration_paired_z=value)


def test_config_requires_arbitration_for_paired_z():
    with pytest.raises(ValueError):
        MappingConfig(stereo_arbitration_paired_z=2.)
    assert MappingConfig().stereo_kinematic_consensus is False
    assert MappingConfig().stereo_arbitration_paired_z is None


def _latch_slam(window=2):
    import threading
    from types import SimpleNamespace
    from shared_slam import SharedSlam
    slam = SharedSlam.__new__(SharedSlam)
    slam.config = SimpleNamespace(stereo_kinematic_consensus=True, bundle_window=window)
    slam.stereo = object()
    slam.map = SimpleNamespace(lock=threading.RLock(), poses=[np.eye(4)])
    slam._kinematic_latch = None
    return slam


def test_latch_keeps_plausible_velocity_for_bounded_frames_only():
    slam = _latch_slam(window=2)
    velocity = _pose(2.6)
    for frame, published in enumerate([.2, .2, .2], start=1):
        slam._kinematic_frame_reference = (slam.map.poses[-1] @ (
            slam._kinematic_latch["velocity"] if slam._kinematic_latch else velocity), velocity)
        slam.map.poses.append(slam.map.poses[-1] @ _pose(published))
        report = slam._update_kinematic_latch(frame, "tracking")
        if frame <= 2:
            assert slam._kinematic_latch["count"] == frame
            np.testing.assert_array_equal(slam._kinematic_latch["velocity"], velocity)
        else:
            assert slam._kinematic_latch is None and report["latched_frames"] == 0


def test_latch_clears_when_published_pose_is_plausible_and_ignores_held_frames():
    slam = _latch_slam()
    slam._kinematic_latch = {"velocity": _pose(2.6), "count": 1}
    slam._kinematic_frame_reference = (_pose(2.6), _pose(2.6))
    slam.map.poses.append(_pose(2.5))
    assert slam._update_kinematic_latch(1, "lost") is None
    assert slam._kinematic_latch["count"] == 1
    slam._update_kinematic_latch(1, "tracking")
    assert slam._kinematic_latch is None
