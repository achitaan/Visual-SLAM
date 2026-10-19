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
    slam.map = SimpleNamespace(lock=threading.RLock(), poses=[np.eye(4), _pose(2.6)],
                               statuses=["tracking", "tracking"])
    slam.verified_stereo_motion = None
    slam.motion_prediction_source = "held_pose"
    slam._kinematic_latch = None
    slam._kinematic_frame_reference = None
    return slam


def _step(slam, motion, status="tracking"):
    slam._kinematic_frame_reference = None
    bound = slam._kinematic_bound()
    slam.map.poses.append(slam.map.poses[-1] @ _pose(motion))
    slam.map.statuses.append(status)
    report = slam._update_kinematic_latch(len(slam.map.poses) - 1, status)
    return bound, report


def test_reference_is_constant_motion_from_accepted_anchor():
    slam = _latch_slam()
    bound, report = _step(slam, 2.6)
    np.testing.assert_allclose(bound[0][:3, 3], [0, 0, 5.2])
    assert report["published_deviation_m"] < 1e-12 and slam._kinematic_latch is None


def test_latch_holds_plausible_velocity_and_expires_by_frame_age():
    slam = _latch_slam(window=2)
    _step(slam, .2)            # frame 2 departs: latch starts at 2
    assert slam._kinematic_latch["start"] == 2
    bound, _ = _step(slam, .2)  # frame 3: reference still uses 2.6 m/frame
    np.testing.assert_allclose(bound[0][:3, 3] - slam.map.poses[2][:3, 3], [0, 0, 2.6])
    assert slam._kinematic_latch["start"] == 2
    _step(slam, .2)            # frame 4 is the window edge
    bound, _ = _step(slam, .2)  # frame 5: age 3 > window, latch expired before use
    np.testing.assert_allclose(bound[0][:3, 3] - slam.map.poses[4][:3, 3], [0, 0, .2])


def test_held_frames_extrapolate_from_anchor_by_elapsed_frames():
    slam = _latch_slam(window=5)
    _step(slam, .2)
    slam.map.poses.append(slam.map.poses[-1].copy())
    slam.map.statuses.append("lost")
    slam._kinematic_frame_reference = None
    bound = slam._kinematic_bound()
    np.testing.assert_allclose(bound[0][:3, 3] - slam.map.poses[2][:3, 3], [0, 0, 5.2])
    assert slam._update_kinematic_latch(3, "lost") is None


def test_shared_rigid_correction_does_not_create_departure():
    slam = _latch_slam()
    slam._kinematic_frame_reference = None
    slam._kinematic_bound()
    slam.map.poses.append(slam.map.poses[-1] @ _pose(2.6))
    slam.map.statuses.append("tracking")
    correction = np.eye(4)
    correction[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
    correction[:3, 3] = [5, -3, 1]
    slam.map.poses = [correction @ pose for pose in slam.map.poses]
    report = slam._update_kinematic_latch(2, "tracking")
    assert report["published_deviation_m"] < 1e-9 and slam._kinematic_latch is None


def test_paired_gate_fails_closed_when_map_rows_unavailable():
    rng = np.random.default_rng(11)
    evidence, baseline = _holdout(60, rng)
    behind = _pose(50.)  # every reserved point is behind this map hypothesis
    report = arbitrate_stereo_pose(behind, np.eye(4), evidence, K, baseline, SIZE,
                                   calibration_identity='k', independent_training_verified=True,
                                   map_holdout_excluded=True, independent_fit_source_ids=[10_000],
                                   independent_fit_target_ids=[10_000], map_fit_target_ids=[10_001],
                                   map_fit_landmark_ids=[10_002], paired_z=2.)
    assert report['map']['reason'] == 'invalid_cheirality'
    assert report['choice'] == 'map' and report['reason'] == 'paired_statistic_unavailable'


class _Frame:
    def __init__(self, pixels, points, size=SIZE):
        self.pixels, self.points, self.image_size = pixels, points, size
        self.descriptors = None


def test_stereo_reference_reverts_to_primary_when_alternative_fails_reverse():
    from mapping_geometry import estimate_stereo_reference
    import cv2 as cv
    rng = np.random.default_rng(3)
    points, pixels, truth = _scene(rng)
    pairs = np.c_[np.arange(len(points)), np.arange(len(points))]
    source = _Frame(np.zeros((len(points), 2)), points)
    # Target depth unavailable for every row: no reverse verification possible.
    target = _Frame(pixels, np.full((len(points), 3), np.nan))
    cv.setRNGSeed(0)
    plain = estimate_stereo_reference(source, target, K, 15, _pose(.25), lambda a, b: pairs)
    cv.setRNGSeed(0)
    bounded = estimate_stereo_reference(source, target, K, 15, _pose(.25), lambda a, b: pairs,
                                        kinematic_bound=(_pose(2.55), .5))
    assert not plain['reverse_checked']
    assert bounded['kinematic_consensus']['reason'] == 'alternative_failed_downstream'
    np.testing.assert_array_equal(bounded['measurement'], plain['measurement'])


def test_stereo_reference_without_bound_passes_no_new_keyword():
    import mapping_geometry
    calls = []
    original = mapping_geometry.estimate_stereo_reference

    def parent_signature(source, target, matrix, min_inliers=15, initial_pose=None,
                         matcher=None, *, capture_rows=False):
        calls.append(1)
        return None
    mapping_geometry.estimate_stereo_reference = parent_signature
    try:
        mapping_geometry.estimate_stereo_reference_with_verified_retry(None, None, K)
    finally:
        mapping_geometry.estimate_stereo_reference = original
    assert calls == [1]


def test_persistent_policy_widens_bound_by_one_g_and_expires_when_vacuous():
    slam = _latch_slam(window=2)
    slam.config.stereo_kinematic_policy = "persistent_reject"
    _step(slam, .2)                      # latch starts at frame 2
    assert slam._kinematic_latch["start"] == 2
    for _ in range(6):                   # beyond bundle_window, still latched
        bound, _ = _step(slam, .2)
    assert slam._kinematic_latch is not None
    assert bound[1] == pytest.approx(.5 + 9.81*.01*(len(slam.map.poses) - 1 - 2))
    # 2.6 m/frame becomes uninformative after (2.6-.5)/.0981 ~ 21.4 frames
    assert slam._kinematic_limit(2 + 22) >= 2.6
    slam._kinematic_frame_reference = None
    slam.map.poses += [slam.map.poses[-1]] * 20
    slam.map.statuses += ["tracking"] * 20
    slam._kinematic_velocity(len(slam.map.poses))
    assert slam._kinematic_latch is None


def test_policy_validation():
    with pytest.raises(ValueError):
        MappingConfig(stereo_kinematic_policy="persistent_reject")
    with pytest.raises(ValueError):
        MappingConfig(stereo_kinematic_consensus=True, stereo_kinematic_policy="other")
    MappingConfig(stereo_kinematic_consensus=True, stereo_kinematic_policy="persistent_reject")


def test_persistent_prior_predicts_with_latched_velocity():
    slam = _latch_slam(window=2)
    slam.config.stereo_kinematic_policy = "persistent_prior"
    _step(slam, .2)                          # frame 2 departs; latch starts
    slam._kinematic_frame_reference = None
    predicted = slam._motion_prediction()
    assert slam.motion_prediction_source == "kinematic_latch"
    np.testing.assert_allclose(predicted[:3, 3] - slam.map.poses[-1][:3, 3], [0, 0, 2.6])
    slam._kinematic_latch = None
    slam._kinematic_frame_reference = None
    slam._motion_prediction()
    assert slam.motion_prediction_source != "kinematic_latch"


def test_minority_alternative_found_only_when_ratio_rules_waived():
    import cv2 as cv
    rng = np.random.default_rng(21)
    points, pixels, truth = _scene(rng, static=40, moving=200)
    cv.setRNGSeed(0)
    primary = estimate_pose(points, pixels, K, SIZE, 15, initial_pose=_pose(.25))
    assert abs(primary[0][2, 3] - .25) < .1
    cv.setRNGSeed(0)
    kept, strict = kinematic_consensus(points, pixels, K, SIZE, 15, primary, (_pose(2.6), .5))
    assert kept is primary and not strict["selected"]
    cv.setRNGSeed(0)
    chosen, relaxed = kinematic_consensus(points, pixels, K, SIZE, 15, primary, (_pose(2.6), .5, True))
    assert relaxed["selected"], relaxed
    assert np.linalg.norm(chosen[0][:3, 3] - truth[:3, 3]) < .1


def test_minority_policy_validates_and_defaults_unchanged():
    MappingConfig(stereo_kinematic_consensus=True, stereo_kinematic_policy="persistent_prior_minority")
    assert MappingConfig().stereo_kinematic_policy == "alternative"


def _stereo_scene(seed, static=50, moving=220):
    """Source/target frames with metric points; static rows are a minority."""
    rng = np.random.default_rng(seed)
    world = np.c_[rng.uniform(-25, 25, static), rng.uniform(-3, 2, static), rng.uniform(12, 60, static)]
    car = np.c_[rng.uniform(-5, -2, moving), rng.uniform(-1, 1, moving), rng.uniform(6, 10, moving)]
    target_pose, car_motion = _pose(2.6), _pose(.25)
    src_pts = np.r_[world, car]
    tgt_pts = np.r_[(world - target_pose[:3, 3]), (car - car_motion[:3, 3])]  # target-camera coordinates
    tgt_px = np.r_[project(world, target_pose, K)[0], project(car, car_motion, K)[0]] + rng.normal(0, .15, (static + moving, 2))
    src_px = project(src_pts, np.eye(4), K)[0] + rng.normal(0, .15, (static + moving, 2))
    keep = ((tgt_px[:, 0] > 5) & (tgt_px[:, 0] < SIZE[0] - 5) & (tgt_px[:, 1] > 5) & (tgt_px[:, 1] < SIZE[1] - 5)
            & (src_px[:, 0] > 5) & (src_px[:, 0] < SIZE[0] - 5) & (src_px[:, 1] > 5) & (src_px[:, 1] < SIZE[1] - 5))
    source = _Frame(src_px[keep], src_pts[keep]); target = _Frame(tgt_px[keep], tgt_pts[keep])
    pairs = np.c_[np.arange(keep.sum()), np.arange(keep.sum())]
    return source, target, pairs, target_pose


def test_stereo_reference_minority_survives_reverse_verification():
    from mapping_geometry import estimate_stereo_reference
    import cv2 as cv
    source, target, pairs, truth = _stereo_scene(31)
    cv.setRNGSeed(0)
    strict = estimate_stereo_reference(source, target, K, 15, _pose(.25), lambda a, b: pairs,
                                       kinematic_bound=(_pose(2.6), .5))
    assert strict['kinematic_consensus']['selected'] is False
    cv.setRNGSeed(0)
    minority = estimate_stereo_reference(source, target, K, 15, _pose(.25), lambda a, b: pairs,
                                         kinematic_bound=(_pose(2.6), .5, True))
    report = minority['kinematic_consensus']
    assert report['selected'] is True, report
    assert minority['reverse_checked'] is True
    assert np.linalg.norm(minority['measurement'][:3, 3] - truth[:3, 3]) < .15


def test_refine_stereo_map_pose_min_ratio_waiver():
    from mapping_geometry import refine_stereo_map_pose
    rng = np.random.default_rng(32)
    depth = rng.uniform(10, 40, 200)
    points = np.c_[rng.uniform(-.5, .5, 200) * depth, rng.uniform(-.2, .2, 200) * depth, depth]
    pixels = project(points, np.eye(4), K)[0]
    right = pixels[:, 0] - K[0, 0] * .537 / points[:, 2]
    ids = np.arange(30)                      # 15% of rows
    solution = (np.eye(4), ids, 0.)
    strict, _ = refine_stereo_map_pose(solution, points, pixels, right, K, .537, SIZE, 15)
    relaxed, _ = refine_stereo_map_pose(solution, points, pixels, right, K, .537, SIZE, 15, min_ratio=0.)
    assert strict is None and relaxed is not None and len(relaxed[1]) == 30


def _bridge_slam(min_inliers=15):
    import threading
    from types import SimpleNamespace
    from shared_slam import SharedSlam
    slam = SharedSlam.__new__(SharedSlam)
    slam.config = SimpleNamespace(stereo_loss_bridge=True, bundle_window=5, min_inliers=min_inliers,
                                  stereo_verified_reference_retry=False)
    slam._match = lambda first, second: np.c_[np.arange(min(len(first), len(second))), np.arange(min(len(first), len(second)))]
    slam.K = K
    slam.stereo = object()
    slam.map = SimpleNamespace(lock=threading.RLock(), poses=[np.eye(4), _pose(2.6)],
                               statuses=["tracking", "tracking"])
    slam.verified_stereo_motion = (_pose(2.6), 1)
    slam._loss_bridge = None
    return slam


def test_loss_bridge_recovers_static_motion_despite_comoving_majority():
    from loop_geometry import StereoLoopFrame
    import cv2 as cv
    source, target, pairs, truth = _stereo_scene(41, static=60, moving=200)
    slam = _bridge_slam()
    slam.previous_stereo_geometry = (StereoLoopFrame(source.pixels, source.points, np.eye(len(pairs), dtype=np.float32), SIZE), 1)
    cv.setRNGSeed(0)
    pose, report, dead = slam._loss_bridge_recover(2, target.pixels, np.eye(len(pairs), dtype=np.float32), target.points, SIZE)
    assert report['reason'] == 'recovered', report
    np.testing.assert_allclose(pose[:3, 3], [0, 0, 5.2], atol=.2)
    assert dead is None and slam._loss_bridge is None


def test_loss_bridge_dead_reckons_and_expires():
    from loop_geometry import StereoLoopFrame
    import shared_slam
    rng = np.random.default_rng(42)
    slam = _bridge_slam()
    junk = lambda n: (rng.uniform(0, 1000, (n, 2)), np.full((n, 3), np.nan), rng.normal(size=(n, 128)).astype(np.float32))
    p, pts, d = junk(40)
    slam.previous_stereo_geometry = (StereoLoopFrame(p, pts, d, SIZE), 1)
    index = 2
    for lost in range(1, shared_slam.LOSS_BRIDGE_MAX_FRAMES + 2):
        p, pts, d = junk(40)
        pose, report, dead = slam._loss_bridge_recover(index, p, d, pts, SIZE)
        assert pose is None
        if lost <= shared_slam.LOSS_BRIDGE_MAX_FRAMES:
            assert report['reason'] == 'not_recovered_dead_reckoned'
            np.testing.assert_allclose(dead[:3, 3], [0, 0, 2.6 * (lost + 1)])
            slam.map.poses.append(dead); slam.map.statuses.append("lost")
        else:
            assert report['reason'] == 'bridge_expired' and dead is None and slam._loss_bridge is None
        index += 1


def test_loss_bridge_default_off():
    assert MappingConfig().stereo_loss_bridge is False


def test_loss_bridge_follows_map_corrections_between_attempts():
    from loop_geometry import StereoLoopFrame
    rng = np.random.default_rng(43)
    slam = _bridge_slam()
    junk = lambda n: (rng.uniform(0, 1000, (n, 2)), np.full((n, 3), np.nan), rng.normal(size=(n, 128)).astype(np.float32))
    p, pts, d = junk(40)
    slam.previous_stereo_geometry = (StereoLoopFrame(p, pts, d, SIZE), 1)
    _, _, dead = slam._loss_bridge_recover(2, *junk(40)[:1], junk(40)[2], junk(40)[1], SIZE)
    slam.map.poses.append(dead); slam.map.statuses.append("lost")
    correction = np.eye(4); correction[:3, 3] = [10., -4., 3.]
    slam.map.poses = [correction @ pose for pose in slam.map.poses]
    p, pts, d = junk(40)
    _, _, dead2 = slam._loss_bridge_recover(3, p, d, pts, SIZE)
    np.testing.assert_allclose(dead2, slam.map.poses[2] @ _pose(2.6))


def test_loss_bridge_counts_physical_points_not_orientation_rows():
    from loop_geometry import StereoLoopFrame
    import cv2 as cv
    source, target, pairs, _ = _stereo_scene(44, static=10, moving=0)
    n = len(pairs)
    # Each physical point appears twice (two SIFT orientations): 2n rows but n points < min_inliers.
    src = StereoLoopFrame(np.r_[source.pixels, source.pixels], np.r_[source.points, source.points],
                          np.eye(2 * n, dtype=np.float32), SIZE)
    slam = _bridge_slam(min_inliers=15)
    slam.previous_stereo_geometry = (src, 1)
    cv.setRNGSeed(0)
    pose, report, _ = slam._loss_bridge_recover(
        2, np.r_[target.pixels, target.pixels], np.eye(2 * n, dtype=np.float32),
        np.r_[target.points, target.points], SIZE)
    assert n < 15 and pose is None and report['reason'] != 'recovered'


def test_loss_bridge_uses_minority_waiver_independent_of_policy(monkeypatch):
    """Pins the reviewed design: bridge measurements always pass the minority flag."""
    import mapping_geometry
    import shared_slam
    from loop_geometry import StereoLoopFrame
    seen = []
    monkeypatch.setattr(shared_slam, "estimate_stereo_reference",
                        lambda *a, **k: seen.append(k.get("kinematic_bound")) or None)
    slam = _bridge_slam()
    slam.config.stereo_kinematic_policy = "alternative"
    rng = np.random.default_rng(45)
    p, d = rng.uniform(0, 1000, (30, 2)), rng.normal(size=(30, 128)).astype(np.float32)
    slam.previous_stereo_geometry = (StereoLoopFrame(p, np.ones((30, 3)), d, SIZE), 1)
    slam._loss_bridge_recover(2, p, d, np.ones((30, 3)), SIZE)
    assert len(seen) == 1 and len(seen[0]) == 3 and seen[0][2] is True
