"""Ordered loading failures and cache ownership at the application boundary."""
from threading import get_ident
from types import SimpleNamespace
import subprocess
import sys

import numpy as np

import pytest

import frame_input


class Preparer:
    def __init__(self, slam):
        self.pending = None
        self.closed = False

    def submit(self, index, image, right, *, input_started):
        assert self.pending is None
        self.pending = SimpleNamespace(index=index, image=image, right=right,
                                       input_started=input_started)

    def take(self, index):
        assert self.pending.index == index
        packet, self.pending = self.pending, None
        return packet

    def close(self):
        self.closed = True
        self.pending = None

    def metadata(self):
        return {"enabled": True}


def test_loading_is_owner_ordered_with_only_one_future(monkeypatch):
    monkeypatch.setattr(frame_input, "FrontendPreparer", Preparer)
    calls = []
    owner = get_ident()
    def load(index):
        calls.append((index, get_ident()))
        return object()
    source = frame_input.OrderedFrameInput(None, load, None, 3)
    try:
        first = source.take(0)
        # Actual sequence contract: 0 is delivered and only 1 is prefetched.
        assert first.index == 0 and calls == [(0, owner), (1, owner)]
        assert source.take(1).index == 1
        assert calls == [(0, owner), (1, owner), (2, owner)]
        assert source.take(2).index == 2
        with pytest.raises(ValueError):
            source.take(3)
    finally:
        source.close()
    assert source.preparer.closed


def test_future_load_failure_is_raised_at_its_frame(monkeypatch):
    monkeypatch.setattr(frame_input, "FrontendPreparer", Preparer)
    error = OSError("frame 1 is unreadable")
    def load(index):
        if index == 1:
            raise error
        assert index == 0
        return object()
    source = frame_input.OrderedFrameInput(None, load, None, 3)
    try:
        # A failure reading future 1 must not suppress the available pose 0.
        assert source.take(0).index == 0
        with pytest.raises(OSError) as caught:
            source.take(1)
        assert caught.value is error
        assert source.metadata()["deferred_input_error_frame"] == 1
    finally:
        source.close()


def test_initial_load_error_and_early_close_preserve_cleanup(monkeypatch):
    monkeypatch.setattr(frame_input, "FrontendPreparer", Preparer)
    def load(index):
        raise ValueError("bad first image")
    source = frame_input.OrderedFrameInput(None, load, None, 1)
    try:
        with pytest.raises(ValueError, match="bad first image"):
            source.take(0)
    finally:
        source.close()
    source.close()
    assert source.preparer.closed
    with pytest.raises(RuntimeError, match="closed"):
        source.take(0)


def test_application_prefetch_exercises_real_ordered_handoff(tmp_path):
    output = tmp_path / 'poses.txt'
    result = subprocess.run([
        sys.executable, '-B', 'src/main.py', '--slam', '--loop-mode', 'off',
        '--prefetch-frontend', '--max-frames', '4', '--no-telemetry',
        '--frame-delay-ms', '0', '--output', str(output)],
        capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    # The existing four-frame sample is a finite-output application smoke test,
    # not an accuracy benchmark or a manufactured reference trajectory.
    values = np.loadtxt(output)
    assert values.shape == (4, 12) and np.isfinite(values).all()
    assert (output.parent / 'poses-map/run.json').exists()


def test_application_rejects_prefetch_without_ordered_slam():
    result = subprocess.run([
        sys.executable, '-B', 'src/main.py', '--prefetch-frontend', '--no-telemetry'],
        capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert '--prefetch-frontend requires --slam --loop-mode off' in result.stderr
