"""Owner-thread image loading and bounded ordered frontend handoff."""

from threading import get_ident
from time import perf_counter

from frame_pipeline import FrontendPreparer


class OrderedFrameInput:
    """Prepare one following frame without sharing an image-loader cache.

    Input availability is the start of the actual image read, not the later
    dequeue time. This is offline bounded lookahead, not sensor-rate replay.
    An unreadable future image is raised at its own ordered consumption.
    """

    def __init__(self, slam, loader, right_loader, frames):
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
            raise ValueError("frames must be a nonnegative integer")
        self._owner = get_ident()
        self._loader = loader
        self._right_loader = right_loader
        self._frames = frames
        self._next = 0
        self._deferred_error = None
        self._closed = False
        self.preparer = FrontendPreparer(slam)

    def _assert_owner(self):
        if get_ident() != self._owner:
            raise RuntimeError("Frame input must be used by its owner thread")

    def _submit(self, index):
        started = perf_counter()
        try:
            image = self._loader(index)
            right = self._right_loader(index) if self._right_loader else None
            self.preparer.submit(index, image, right, input_started=started)
        except Exception as error:
            # Keep frame t usable if reading t+1 failed. The original exception
            # is raised before processing t+1, with no skipped input frame.
            self._deferred_error = (index, error)

    def take(self, index):
        self._assert_owner()
        if self._closed:
            raise RuntimeError("Frame input is closed")
        if index != self._next or index >= self._frames:
            raise ValueError("Frame input requires consecutive in-range indices")
        if index == 0:
            self._submit(index)
        if self._deferred_error is not None:
            failed_index, error = self._deferred_error
            if failed_index != index:
                raise RuntimeError("Deferred input error has inconsistent frame identity")
            raise error
        packet = self.preparer.take(index)
        self._next += 1
        if self._next < self._frames:
            self._submit(self._next)
        return packet

    def close(self):
        self._assert_owner()
        if not self._closed:
            self._closed = True
            self.preparer.close()

    def metadata(self):
        return {
            **self.preparer.metadata(),
            "input_loading_owner": "tracking thread",
            "input_timing": "actual image-read start; includes preparation and queue age",
            "sensor_rate_replay": False,
            "lookahead_frames": 1,
            "deferred_input_error_frame": (
                self._deferred_error[0] if self._deferred_error else None),
        }
