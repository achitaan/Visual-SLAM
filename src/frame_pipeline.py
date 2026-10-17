"""Bounded, opt-in preparation of one future frame using private OpenCV objects.

Only image operations run in the worker. Stereo support, tracking, and map
mutation remain at the original ordered SharedSlam.process boundary.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from threading import Lock, get_ident
from time import perf_counter
from typing import TYPE_CHECKING
import weakref

import cv2 as cv
import numpy as np

if TYPE_CHECKING:
    from shared_slam import SharedSlam

MAX_IMAGE_PIXELS = 2_000_000
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_BUFFER_BYTES = 512 * 1024 * 1024
MAX_FEATURE_ROWS = 20_000  # SIFT may exceed nfeatures on tied responses.
_SIFT = ('NFeatures', 'NOctaveLayers', 'ContrastThreshold', 'EdgeThreshold', 'Sigma')
_STEREO = ('MinDisparity', 'NumDisparities', 'BlockSize', 'P1', 'P2',
           'Disp12MaxDiff', 'PreFilterCap', 'UniquenessRatio', 'SpeckleWindowSize',
           'SpeckleRange', 'Mode')


def _freeze(array: np.ndarray) -> np.ndarray:
    """Own immutable storage, including against ndarray.setflags(write=True)."""
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


def _array_identity(array: np.ndarray) -> tuple:
    value = np.asarray(array)
    return value.shape, value.dtype.str, value.tobytes()


def _binding(slam: 'SharedSlam') -> tuple:
    detector = slam.detector
    if (type(detector) is not cv.SIFT
            or detector is not slam._frame_pipeline_original_detector):
        raise ValueError('Frame preparation requires the original SharedSlam SIFT detector; '
                         'use direct processing for replaced/custom detectors')
    sift = tuple(getattr(detector, 'get' + name)() for name in _SIFT)
    if not 1 <= sift[0] <= 10_000:
        raise ValueError('Frame preparation requires SIFT nfeatures between 1 and 10000')
    stereo = None
    if slam.stereo is not None:
        matcher = slam.stereo.stereo
        if type(matcher) is not cv.StereoSGBM:
            raise ValueError('Frame preparation requires an OpenCV StereoSGBM matcher; '
                             'use direct processing for custom stereo matchers')
        stereo = (tuple(getattr(matcher, 'get' + name)() for name in _STEREO),
                  _array_identity(slam.stereo.Q), float(slam.stereo.baseline))
    return (tuple((f.name, getattr(slam.config, f.name)) for f in fields(slam.config)),
            tuple((f.name, getattr(slam.performance, f.name)) for f in fields(slam.performance)),
            _array_identity(slam.K), _array_identity(slam.inverse_K),
            repr(slam.stereo_search_config), sift, detector.descriptorType(), stereo)


@dataclass
class _Lease:
    owner: object
    binding: tuple
    thread: int
    packet: object = None
    consumed: bool = False


@dataclass(frozen=True, eq=False)
class PreparedFrame:
    index: int
    image: np.ndarray
    right: np.ndarray | None
    input_started: float
    ready_at: float
    preparation_seconds: float
    pixels: np.ndarray
    descriptors: np.ndarray
    disparity: np.ndarray | None
    buffer_bytes: int
    _lease: _Lease = field(repr=False)

    def consume(self, slam: 'SharedSlam', index: int, image: np.ndarray,
                right: np.ndarray | None) -> None:
        """Validate before any SLAM mutation; a valid packet is single-use."""
        lease = self._lease
        if lease.thread != get_ident():
            raise RuntimeError('Prepared frames must be consumed on their submitting thread')
        if lease.packet is None or lease.packet() is not self or lease.owner() is not slam:
            raise ValueError('Prepared frame belongs to a different packet or SLAM instance')
        if lease.consumed:
            raise ValueError('Prepared frame has already been consumed')
        if index != self.index or index != len(slam.map.poses):
            raise ValueError('Prepared frame index must match the next consecutive SLAM frame')
        if image is not self.image or right is not self.right:
            raise ValueError('Prepared processing requires the packet-owned image and right image')
        if _binding(slam) != lease.binding:
            raise ValueError('SLAM configuration/calibration changed after frame preparation')
        lease.consumed = True


def _prepare(index: int, image: np.ndarray, right: np.ndarray | None,
             input_started: float, lease: _Lease, detector: object,
             matcher: object | None) -> PreparedFrame:
    start = perf_counter()
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    keypoints, desc = detector.detectAndCompute(gray, None)
    if len(keypoints) > MAX_FEATURE_ROWS:
        raise ValueError(f'Prepared feature count exceeds {MAX_FEATURE_ROWS}; use direct processing')
    pixels = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)
    desc = desc if desc is not None else np.empty((0, 128), np.float32)
    disparity = None
    if matcher is not None:
        right_gray = cv.cvtColor(right, cv.COLOR_BGR2GRAY) if right.ndim == 3 else right
        # Identical arithmetic and dtype to SharedSlam._extract.
        disparity = matcher.compute(gray, right_gray).astype(np.float32) / 16.0
    pixels, desc = _freeze(pixels), _freeze(desc)
    disparity = None if disparity is None else _freeze(disparity)
    buffer_bytes = sum(a.nbytes for a in (image, right, pixels, desc, disparity) if a is not None)
    if buffer_bytes > MAX_BUFFER_BYTES:
        raise ValueError('Prepared buffers exceed memory limit; use direct processing')
    ready = perf_counter()
    packet = PreparedFrame(index, image, right, input_started, ready, ready-start,
                           pixels, desc, disparity, buffer_bytes, lease)
    lease.packet = weakref.ref(packet)
    return packet


class FrontendPreparer:
    """One outstanding future, no image loaders, no map access in the worker.

    submit/take/close belong to one owner thread. metadata is safe to inspect
    from any thread. Limits bound admitted inputs and estimated native buffers;
    OpenCV allocator overhead is not a measured resident-memory guarantee.
    """

    def __init__(self, slam: 'SharedSlam') -> None:
        self._owner = weakref.ref(slam)
        self._thread = get_ident()
        self._binding = _binding(slam)
        sift, descriptor_type, stereo = self._binding[5:]
        self._detector = cv.SIFT_create(*sift, descriptorType=descriptor_type)
        self._matcher = None
        if stereo is not None:
            self._matcher = cv.StereoSGBM_create()
            for name, value in zip(_STEREO, stereo[0]):
                getattr(self._matcher, 'set' + name)(value)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frame-preparation')
        self._pending: tuple[int, Future] | None = None
        self._closed = False
        self._last_submitted = None
        self._lock = Lock()
        self._stats = dict(submitted=0, prepared=0, completed=0, failed=0, cancelled=0, discarded=0,
                           max_outstanding=0, current_pending=0, consumer_wait_seconds=0.0,
                           preparation_seconds=0.0, ready_age_seconds=0.0,
                           max_ready_age_seconds=0.0, max_buffer_bytes=0,
                           max_estimated_working_bytes=0)

    def _check_thread(self) -> None:
        if get_ident() != self._thread:
            raise RuntimeError('Frame preparer must be used on its creating thread')

    def submit(self, index: int, image: np.ndarray, right: np.ndarray | None,
               *, input_started: float | None = None) -> None:
        self._check_thread()
        if self._closed:
            raise RuntimeError('Frame preparer is closed')
        if self._pending is not None:
            raise RuntimeError('Frame preparation capacity is one; take the pending frame first')
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError('Prepared frame index must be a nonnegative integer')
        if self._last_submitted is not None and index != self._last_submitted + 1:
            raise ValueError('Prepared frames must be submitted in consecutive order')
        slam = self._owner()
        if slam is None or _binding(slam) != self._binding:
            raise ValueError('SLAM configuration/calibration changed; recreate the frame preparer')
        arrays = [a for a in (image, right) if a is not None]
        if image is None:
            raise ValueError('Missing image')
        for a in arrays:
            if (not isinstance(a, np.ndarray) or a.dtype != np.uint8
                    or a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (3, 4))
                    or not a.size):
                raise ValueError('Frame preparation requires nonempty uint8 grayscale/BGR/BGRA images')
            if a.shape[0] * a.shape[1] > MAX_IMAGE_PIXELS:
                raise ValueError(f'Frame preparation image exceeds {MAX_IMAGE_PIXELS} pixels; use direct processing')
        if self._matcher is not None and (right is None or right.shape[:2] != image.shape[:2]):
            raise ValueError('Stereo requires matching right image')
        if sum(a.nbytes for a in arrays) > MAX_INPUT_BYTES:
            raise ValueError('Frame preparation image bytes exceed limit; use direct processing')
        disparity_count = 0 if self._matcher is None else self._binding[-1][0][1]
        estimated = image.shape[0] * image.shape[1] * (128 + 2 * abs(disparity_count)) + MAX_FEATURE_ROWS * 1024
        if estimated > MAX_BUFFER_BYTES:
            raise ValueError('Frame preparation estimated working buffers exceed 512 MiB; '
                             'reduce image size/disparity range or use direct processing')
        started = perf_counter() if input_started is None else float(input_started)
        if not np.isfinite(started):
            raise ValueError('input_started must be a finite perf_counter timestamp')
        image = _freeze(image)
        right = None if right is None else _freeze(right)
        lease = _Lease(self._owner, self._binding, self._thread)
        future = self._executor.submit(self._run, int(index), image, right, started,
                                       lease, self._detector, self._matcher)
        self._pending = int(index), future
        self._last_submitted = int(index)
        with self._lock:
            self._stats['submitted'] += 1
            self._stats['current_pending'] = 1
            self._stats['max_outstanding'] = 1
            self._stats['max_estimated_working_bytes'] = max(self._stats['max_estimated_working_bytes'], estimated)

    def _run(self, *args) -> PreparedFrame:
        # Scalar telemetry only; _prepare never accesses the SLAM owner.
        try:
            packet = _prepare(*args)
        except BaseException:
            with self._lock:
                self._stats['failed'] += 1
            raise
        with self._lock:
            self._stats['prepared'] += 1
            self._stats['preparation_seconds'] += packet.preparation_seconds
            self._stats['max_buffer_bytes'] = max(self._stats['max_buffer_bytes'], packet.buffer_bytes)
        return packet

    def take(self, index: int) -> PreparedFrame:
        self._check_thread()
        if self._pending is None or self._pending[0] != index:
            raise ValueError('Requested frame does not match the pending prepared frame')
        future = self._pending[1]
        start = perf_counter()
        try:
            packet = future.result()  # Ordered propagation of the original worker exception.
            age = max(0.0, perf_counter() - packet.ready_at)
            with self._lock:
                self._stats['completed'] += 1
                self._stats['ready_age_seconds'] += age
                self._stats['max_ready_age_seconds'] = max(self._stats['max_ready_age_seconds'], age)
            return packet
        finally:
            self._pending = None
            with self._lock:
                self._stats['current_pending'] = 0
                self._stats['consumer_wait_seconds'] += perf_counter() - start

    def close(self) -> None:
        self._check_thread()
        if self._closed:
            return
        self._closed = True
        pending = self._pending
        if pending is not None:
            cancelled = pending[1].cancel()
            with self._lock:
                self._stats['cancelled' if cancelled else 'discarded'] += 1
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._pending = None
        with self._lock:
            self._stats['current_pending'] = 0

    def metadata(self) -> dict:
        with self._lock:
            return {'enabled': True, 'mode': 'one_future_frame', 'capacity': 1, 'closed': self._closed,
                    'max_image_pixels': MAX_IMAGE_PIXELS, 'max_input_bytes': MAX_INPUT_BYTES,
                    'buffer_limit_bytes': MAX_BUFFER_BYTES, **self._stats}
