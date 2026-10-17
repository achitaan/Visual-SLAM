"""Exact frontend oracle: the established direct SharedSlam extraction path."""
from dataclasses import replace
from threading import Event, Thread
from time import perf_counter, sleep

import cv2 as cv
import numpy as np
import pytest

import frame_pipeline as pipeline
from frame_pipeline import FrontendPreparer
from shared_slam import MappingConfig, SharedSlam, StereoCamera


@pytest.fixture
def make_slam():
    instances = []
    def make(*, stereo=True, policy='supported'):
        k = np.array([[100., 0, 80], [0, 100., 48], [0, 0, 1]])
        q = np.array([[1., 0, 0, -80], [0, 1., 0, -48],
                      [0, 0, 0, 100.], [0, 0, 2., 0]])
        matcher = cv.StereoSGBM_create(minDisparity=0, numDisparities=16,
            blockSize=5, P1=200, P2=800, disp12MaxDiff=1, preFilterCap=31,
            uniquenessRatio=7, speckleWindowSize=0, speckleRange=2,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
        slam = SharedSlam(k, stereo=StereoCamera(matcher, q, .5) if stereo else None,
                         config=MappingConfig(features=80, loop_mode='off',
                             stereo_depth_policy=policy, bundle_enabled=False))
        instances.append(slam)
        return slam
    yield make
    for slam in instances:
        slam.close()


def images(color=False, empty=False):
    left = np.zeros((96, 160), np.uint8) if empty else np.random.default_rng(91).integers(0, 256, (96, 160), np.uint8)
    right = np.roll(left, -6, axis=1)
    if color:
        left, right = (cv.cvtColor(a, cv.COLOR_GRAY2BGR) for a in (left, right))
    return left, right


@pytest.mark.parametrize('color,empty', [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize('policy', ['supported', 'verified_fallback', 'verified_all'])
def test_exact_opencv_oracle(make_slam, color, empty, policy):
    direct, candidate = make_slam(policy=policy), make_slam(policy=policy)
    left, right = images(color, empty)
    direct._prepare_frame_images(left, right)
    expected = direct._extract(left, right)
    preparer = FrontendPreparer(candidate)
    try:
        preparer.submit(0, left, right)
        frame = preparer.take(0)
        # Oracle is the original direct OpenCV SIFT/SGBM arithmetic above.
        np.testing.assert_array_equal(frame.pixels, expected[0])
        np.testing.assert_array_equal(frame.descriptors, expected[1])
        np.testing.assert_array_equal(frame.disparity, direct.current_disparity)
        assert frame.pixels.dtype == expected[0].dtype
        assert frame.descriptors.dtype == expected[1].dtype
        candidate.process(0, frame.image, frame.right, prepared=frame)
        # Stereo measurements are still produced by the direct owner method.
        actual = candidate._measure_stereo_pixels(frame.pixels)
        np.testing.assert_array_equal(actual[0], expected[2])
        np.testing.assert_array_equal(actual[1], expected[3])
    finally:
        preparer.close()


def test_exact_process_integration(make_slam):
    direct, candidate = make_slam(), make_slam()
    left, right = images()
    preparer = FrontendPreparer(candidate)
    try:
        for index in range(2):
            expected = direct.process(index, left, right)
            preparer.submit(index, left, right)
            frame = preparer.take(index)
            actual = candidate.process(index, frame.image, frame.right, prepared=frame)
            # Established direct process is the trajectory/state oracle.
            np.testing.assert_array_equal(candidate.map.poses, direct.map.poses)
            assert candidate.map.statuses == direct.map.statuses
            assert candidate.diagnostics == direct.diagnostics
            assert candidate.bundle_reports == direct.bundle_reports
            assert actual[1] == expected[1]
            np.testing.assert_array_equal(actual[0], expected[0])
    finally:
        preparer.close()


def test_ownership_and_no_future_state_writes(make_slam):
    slam = make_slam()
    left, right = images()
    saved = left.copy()
    preparer = FrontendPreparer(slam)
    try:
        preparer.submit(0, left, right, input_started=perf_counter())
        left[:] = 0
        right[:] = 0
        frame = preparer.take(0)
        np.testing.assert_array_equal(frame.image, saved)
        assert slam.current_disparity is None
        assert slam._supported_extraction is None
        assert not slam.map.poses
        for array in (frame.image, frame.right, frame.pixels, frame.descriptors, frame.disparity):
            with pytest.raises(ValueError):
                array.setflags(write=True)
        with pytest.raises(Exception):
            frame.index = 9
    finally:
        preparer.close()


@pytest.mark.parametrize('bad', ['frame', 'image', 'right', 'config', 'calibration', 'detector', 'matcher', 'foreign', 'forged'])
def test_reject_packet_before_mutation(make_slam, bad):
    slam = make_slam()
    left, right = images()
    preparer = FrontendPreparer(slam)
    try:
        preparer.submit(0, left, right)
        frame = preparer.take(0)
        index, image, right_image = 0, frame.image, frame.right
        if bad == 'frame': index = 1
        if bad == 'image': image = image.copy()
        if bad == 'right': right_image = right_image.copy()
        if bad == 'config': slam.config = replace(slam.config, min_inliers=22)
        if bad == 'calibration': slam.K[0, 0] += 1
        if bad == 'detector': slam.detector.setSigma(2.)
        if bad == 'matcher': slam.stereo.stereo.setMode(cv.STEREO_SGBM_MODE_HH)
        if bad == 'foreign': slam = make_slam()
        if bad == 'forged': frame = replace(frame)
        sentinel = object()
        slam._active_frontend_seed_payload = sentinel
        with pytest.raises(ValueError):
            slam.process(index, image, right_image, prepared=frame)
        assert slam._active_frontend_seed_payload is sentinel
        assert slam.current_disparity is None
        assert not slam.map.poses
    finally:
        preparer.close()


def test_single_consumption(make_slam):
    slam = make_slam()
    preparer = FrontendPreparer(slam)
    try:
        preparer.submit(0, *images())
        frame = preparer.take(0)
        slam.process(0, frame.image, frame.right, prepared=frame)
        with pytest.raises(ValueError, match='already been consumed'):
            slam.process(0, frame.image, frame.right, prepared=frame)
        assert len(slam.map.poses) == 1
    finally:
        preparer.close()


def test_live_opencv_parameters_cloned(make_slam):
    slam = make_slam()
    slam.detector.setSigma(1.8)
    slam.detector.setEdgeThreshold(8.)
    slam.detector.setNOctaveLayers(4)
    slam.detector.setContrastThreshold(.03)
    slam.stereo.stereo.setMode(cv.STEREO_SGBM_MODE_HH)
    preparer = FrontendPreparer(slam)
    try:
        for name in pipeline._SIFT:
            assert getattr(slam.detector, 'get'+name)() == getattr(preparer._detector, 'get'+name)()
        for name in pipeline._STEREO:
            assert getattr(slam.stereo.stereo, 'get'+name)() == getattr(preparer._matcher, 'get'+name)()
        assert slam.detector.descriptorType() == preparer._detector.descriptorType()
    finally:
        preparer.close()


@pytest.mark.parametrize('custom', ['detector', 'matcher', 'replaced_sift'])
def test_custom_admission(make_slam, custom):
    slam = make_slam()
    if custom == 'detector': slam.detector = object()
    if custom == 'replaced_sift': slam.detector = cv.SIFT_create(80)
    if custom == 'matcher': slam.stereo = StereoCamera(object(), slam.stereo.Q, .5)
    with pytest.raises(ValueError, match='requires'):
        FrontendPreparer(slam)


def test_slow_producer_capacity_order_and_stats(make_slam, monkeypatch):
    original = pipeline._prepare
    entered, release = Event(), Event()
    def slow(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(pipeline, '_prepare', slow)
    preparer = FrontendPreparer(make_slam())
    try:
        preparer.submit(0, *images())
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match='capacity'):
            preparer.submit(1, *images())
        with pytest.raises(ValueError, match='pending'):
            preparer.take(1)
        assert preparer.metadata()['current_pending'] == 1
        release.set()
        frame = preparer.take(0)
        assert frame.index == 0
        report = preparer.metadata()
        assert report['max_outstanding'] == 1
        assert report['completed'] == 1 and report['current_pending'] == 0
        assert report['preparation_seconds'] >= 0
        assert report['max_buffer_bytes'] == frame.buffer_bytes
    finally:
        release.set()
        preparer.close()


def test_worker_exception_propagates_at_take(make_slam, monkeypatch):
    failure = RuntimeError('deliberate preparation failure')
    def fail(*args): raise failure
    monkeypatch.setattr(pipeline, '_prepare', fail)
    preparer = FrontendPreparer(make_slam())
    try:
        preparer.submit(0, *images())
        with pytest.raises(RuntimeError) as caught:
            preparer.take(0)
        assert caught.value is failure
        assert preparer.metadata()['failed'] == 1
        assert preparer.metadata()['current_pending'] == 0
    finally:
        preparer.close()


def test_close_joins_running_and_is_idempotent(make_slam, monkeypatch):
    entered, release, finished = Event(), Event(), Event()
    original = pipeline._prepare
    def slow(*args):
        entered.set()
        assert release.wait(5)
        result = original(*args)
        finished.set()
        return result
    monkeypatch.setattr(pipeline, '_prepare', slow)
    preparer = FrontendPreparer(make_slam())
    preparer.submit(0, *images())
    assert entered.wait(5)
    helper = Thread(target=lambda: (sleep(.03), release.set()))
    helper.start()
    preparer.close()
    helper.join()
    assert finished.is_set()
    assert preparer.metadata()['closed']
    assert preparer.metadata()['current_pending'] == 0
    preparer.close()
    with pytest.raises(RuntimeError, match='closed'):
        preparer.submit(1, *images())


def test_close_cancels_not_started(make_slam):
    preparer = FrontendPreparer(make_slam())
    release = Event()
    blocker = preparer._executor.submit(release.wait, 5)
    preparer.submit(0, *images())
    helper = Thread(target=lambda: (sleep(.03), release.set()))
    helper.start()
    preparer.close()
    helper.join()
    assert blocker.done()
    assert preparer.metadata()['cancelled'] == 1


@pytest.mark.parametrize('bad', ['dtype', 'shape', 'missing', 'pixels', 'features', 'buffers'])
def test_bounded_admission(make_slam, bad, monkeypatch):
    slam = make_slam()
    left, right = images()
    if bad == 'features': slam.detector.setNFeatures(0)
    if bad == 'features':
        with pytest.raises(ValueError, match='nfeatures'):
            FrontendPreparer(slam)
        return
    preparer = FrontendPreparer(slam)
    if bad == 'dtype': left = left.astype(np.float32)
    if bad == 'shape': right = right[:, :20]
    if bad == 'missing': right = None
    if bad == 'pixels': monkeypatch.setattr(pipeline, 'MAX_IMAGE_PIXELS', 1)
    if bad == 'buffers': monkeypatch.setattr(pipeline, 'MAX_BUFFER_BYTES', 1)
    try:
        with pytest.raises(ValueError): preparer.submit(0, left, right)
        assert preparer.metadata()['submitted'] == 0
    finally:
        preparer.close()


def test_monocular_exact_oracle(make_slam):
    slam = make_slam(stereo=False)
    left, _ = images(color=True)
    expected = slam._extract(left, None)
    preparer = FrontendPreparer(slam)
    try:
        preparer.submit(0, left, None)
        frame = preparer.take(0)
        np.testing.assert_array_equal(frame.pixels, expected[0])
        np.testing.assert_array_equal(frame.descriptors, expected[1])
        assert frame.disparity is None
        slam.process(0, frame.image, None, prepared=frame)
    finally:
        preparer.close()


def test_future_preparation_overlaps_owner_and_preserves_sequence(make_slam, monkeypatch):
    direct, candidate = make_slam(), make_slam()
    direct.config = replace(direct.config, stereo_raw_reference_retry=True)
    candidate.config = replace(candidate.config, stereo_raw_reference_retry=True)
    left, right = images()
    sequence = [(np.roll(left, i, axis=1), np.roll(right, i, axis=1)) for i in range(4)]
    for index, pair in enumerate(sequence):
        direct.process(index, *pair)
    # Fail if the prepared path changes process-wide OpenCV configuration.
    def forbidden(*args): raise AssertionError('global OpenCV setting changed')
    monkeypatch.setattr(cv, 'setRNGSeed', forbidden)
    monkeypatch.setattr(cv, 'setNumThreads', forbidden)
    preparer = FrontendPreparer(candidate)
    try:
        preparer.submit(0, *sequence[0])
        for index in range(len(sequence)):
            frame = preparer.take(index)
            if index + 1 < len(sequence):
                preparer.submit(index + 1, *sequence[index + 1])
            candidate.process(index, frame.image, frame.right, prepared=frame)
        # Oracle is the same ordered direct sequence, including supported stereo.
        np.testing.assert_array_equal(candidate.map.poses, direct.map.poses)
        assert candidate.map.statuses == direct.map.statuses
        assert candidate.diagnostics == direct.diagnostics
        assert candidate.bundle_reports == direct.bundle_reports
        for actual, expected in zip(candidate._supported_extraction, direct._supported_extraction):
            np.testing.assert_array_equal(actual, expected)
        assert len(candidate.map.landmarks) == len(direct.map.landmarks)
        for key in direct.map.landmarks:
            np.testing.assert_array_equal(candidate.map.landmarks[key].position,
                                          direct.map.landmarks[key].position)
    finally:
        preparer.close()


def test_process_failure_still_consumes_packet(make_slam, monkeypatch):
    slam = make_slam()
    preparer = FrontendPreparer(slam)
    try:
        preparer.submit(0, *images())
        frame = preparer.take(0)
        def fail(*args, **kwargs): raise RuntimeError('owner failure')
        monkeypatch.setattr(slam, '_process_frame', fail)
        with pytest.raises(RuntimeError, match='owner failure'):
            slam.process(0, frame.image, frame.right, prepared=frame)
        with pytest.raises(ValueError, match='consumed'):
            slam.process(0, frame.image, frame.right, prepared=frame)
    finally:
        preparer.close()


def test_transport_stays_immutable_with_writable_owner_descriptors(make_slam, monkeypatch):
    slam = make_slam()
    slam.config = replace(slam.config, stereo_pose_arbitration=True)
    preparer = FrontendPreparer(slam)
    try:
        preparer.submit(0, *images())
        frame = preparer.take(0)
        original = slam._capture_supported_stereo
        seen = []
        def capture(index, pixels, descriptors, size):
            # Direct SIFT supplies writable descriptors; preserve that native
            # consumer contract without exposing immutable transport storage.
            assert descriptors.flags.writeable
            assert not np.shares_memory(descriptors, frame.descriptors)
            np.testing.assert_array_equal(descriptors, frame.descriptors)
            seen.append(index)
            return original(index, pixels, descriptors, size)
        monkeypatch.setattr(slam, '_capture_supported_stereo', capture)
        slam.process(0, frame.image, frame.right, prepared=frame)
        assert seen == [0]
        assert not frame.descriptors.flags.writeable
    finally:
        preparer.close()
