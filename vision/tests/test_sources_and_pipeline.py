import threading
import time

import numpy as np
import pytest

from xdms_vision.capture.pipeline import CapturePipeline
from xdms_vision.capture.sources import CameraSource, Frame, SourceInfo, VideoFileSource, open_source
from xdms_vision.errors import DecodeError, SourceUnavailableError


def test_video_source_metadata_and_monotonic_timestamps(video_30):
    src = VideoFileSource(str(video_30))
    assert (src.info.width, src.info.height, src.info.nominal_fps) == (320, 240, 30.0)
    assert len(src.info.sha256) == 64
    frames = []
    while (f := src.read()) is not None:
        frames.append(f)
    src.close()
    assert len(frames) == 30
    assert [f.source_frame_index for f in frames] == list(range(30))
    ts = [f.t_capture_ns for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
    assert abs(ts[1] - ts[0] - 33_333_333) < 1_000_000  # ~1/30 s


def test_video_missing_and_corrupt(tmp_path, corrupt_video):
    with pytest.raises(SourceUnavailableError, match="not found"):
        VideoFileSource(str(tmp_path / "missing.mp4"))
    with pytest.raises(DecodeError):
        VideoFileSource(str(corrupt_video))


def test_camera_unavailable_is_clear_error():
    with pytest.raises(SourceUnavailableError, match="could not be opened"):
        CameraSource(97)


def test_open_source_requires_exactly_one():
    with pytest.raises(ValueError):
        open_source()


def test_video_pipeline_has_zero_drops_and_keeps_order(video_30):
    pipe = CapturePipeline(VideoFileSource(str(video_30))).start()
    got = []
    while (f := pipe.get(timeout=5)) is not None:
        time.sleep(0.002)  # slow consumer => backpressure, not drops
        got.append(f.source_frame_index)
    pipe.stop()
    assert got == list(range(30))
    assert pipe.stats.frames_dropped == 0 and pipe.stats.max_queue_depth <= 2


class FakeLiveSource:
    """Produces frames as fast as possible, like a camera that never waits for the consumer."""

    def __init__(self, n=200, fail_at=None):
        self.info = SourceInfo(kind="camera", width=8, height=8, nominal_fps=30.0, index=0, backend="any",
                               live=True)
        self.n, self.i, self.fail_at = n, 0, fail_at
        self.closed = threading.Event()

    def read(self):
        if self.fail_at is not None and self.i == self.fail_at:
            raise SourceUnavailableError("camera unplugged")
        if self.i >= self.n:
            return None
        f = Frame(np.zeros((8, 8, 3), np.uint8), self.i, self.i * 1000)
        self.i += 1
        time.sleep(0.0005)
        return f

    def close(self):
        self.closed.set()


def test_live_pipeline_drops_oldest_and_stays_bounded():
    pipe = CapturePipeline(FakeLiveSource(n=300)).start()
    got = []
    while (f := pipe.get(timeout=5)) is not None:
        time.sleep(0.01)  # slow "inference"
        got.append(f.source_frame_index)
    pipe.stop()
    assert pipe.stats.frames_dropped > 0
    assert pipe.stats.max_queue_depth <= 2
    assert got == sorted(got)  # never out of order
    assert pipe.stats.frames_read == 300 == len(got) + pipe.stats.frames_dropped


def test_source_error_surfaces_to_consumer():
    src = FakeLiveSource(n=100, fail_at=5)
    pipe = CapturePipeline(src, drop_oldest=False).start()
    with pytest.raises(SourceUnavailableError, match="unplugged"):
        while pipe.get(timeout=5) is not None:
            pass
    pipe.stop()
    assert src.closed.is_set()


def test_stop_mid_stream_is_prompt():
    src = FakeLiveSource(n=10**9)
    pipe = CapturePipeline(src).start()
    pipe.get(timeout=5)
    t = time.monotonic()
    pipe.stop()
    assert time.monotonic() - t < 2.0 and src.closed.is_set()
