"""Frame sources (OpenCV). Every frame carries a session-relative monotonic capture timestamp.

Timestamp policy (docs/architecture.md):
- Camera: ``time.monotonic_ns()`` taken immediately after ``grab()``, relative to the first frame.
  Processing time is never used as capture time.
- Video file: media time from the decoder (CAP_PROP_POS_MSEC). If the decoder reports a non-increasing
  value, the source falls back to ``frame_number / nominal_fps`` and records that in ``timestamp_mode``.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np

from ..errors import DecodeError, SourceUnavailableError

_BACKENDS = {"any": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "v4l2": cv2.CAP_V4L2,
             "avfoundation": cv2.CAP_AVFOUNDATION}


@dataclass(frozen=True)
class Frame:
    image_bgr: np.ndarray
    source_frame_index: int
    t_capture_ns: int


@dataclass
class SourceInfo:
    kind: str  # "camera" | "video"
    width: int
    height: int
    nominal_fps: float
    index: int | None = None
    backend: str | None = None
    path: str | None = None
    sha256: str | None = None
    frame_count: int | None = None
    live: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_manifest(self) -> dict[str, Any]:
        if self.kind == "camera":
            d: dict[str, Any] = {"kind": "camera", "index": self.index, "backend": self.backend,
                                 "width": self.width, "height": self.height}
            if self.nominal_fps > 0:
                d["nominal_fps"] = self.nominal_fps
            if self.extra.get("flipped_horizontal"):
                d["flipped_horizontal"] = True
            return d
        d = {"kind": "video", "path": self.path, "width": self.width, "height": self.height,
             "nominal_fps": self.nominal_fps}
        if self.sha256:
            d["sha256"] = self.sha256
        if self.frame_count is not None and self.frame_count >= 0:
            d["frame_count"] = self.frame_count
        if self.extra.get("flipped_horizontal"):
            d["flipped_horizontal"] = True
        return d


class FrameSource(Protocol):
    info: SourceInfo

    def read(self) -> Frame | None:
        """Next frame, or None at end of stream. Raises DecodeError/SourceUnavailableError."""

    def close(self) -> None: ...


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class VideoFileSource:
    def __init__(self, path: str, *, hash_file: bool = True) -> None:
        if not os.path.isfile(path):
            raise SourceUnavailableError(f"Video file not found: {path}")
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise DecodeError(f"Could not open video '{path}'. The format or codec may be unsupported.")
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or -1)
        if w <= 0 or h <= 0:
            self._cap.release()
            raise DecodeError(f"Video '{path}' reports invalid dimensions ({w}x{h}).")
        if fps <= 0 or fps > 1000:
            fps = 30.0  # recorded as an assumption below
            assumed = True
        else:
            assumed = False
        self.info = SourceInfo(kind="video", width=w, height=h, nominal_fps=fps, path=os.path.abspath(path),
                               sha256=sha256_file(path) if hash_file else None,
                               frame_count=n if n > 0 else None, live=False,
                               extra={"fps_assumed": assumed})
        self._next_index = 0
        self._last_t_ns = -1
        self.timestamp_mode = "decoder"

    def read(self) -> Frame | None:
        ok, img = self._cap.read()
        if not ok or img is None:
            return None
        idx = self._next_index
        self._next_index += 1
        t_ns = -1
        if self.timestamp_mode == "decoder":
            pos_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            t_ns = int(round(pos_ms * 1_000_000)) if pos_ms is not None and pos_ms >= 0 else -1
            if t_ns <= self._last_t_ns:
                self.timestamp_mode = "frame_index"
        if self.timestamp_mode == "frame_index":
            t_ns = int(round(idx * 1e9 / self.info.nominal_fps))
            if t_ns <= self._last_t_ns:  # can happen right after switching modes
                t_ns = self._last_t_ns + 1
        self._last_t_ns = t_ns
        return Frame(img, idx, t_ns)

    def close(self) -> None:
        self._cap.release()


class CameraSource:
    def __init__(self, index: int, *, backend: str = "any", width: int | None = None,
                 height: int | None = None, fps: float | None = None, read_timeout_s: float = 5.0) -> None:
        if backend not in _BACKENDS:
            raise SourceUnavailableError(f"Unknown camera backend '{backend}'. Use one of: {', '.join(_BACKENDS)}.")
        self._cap = cv2.VideoCapture(index, _BACKENDS[backend])
        if not self._cap.isOpened():
            raise SourceUnavailableError(
                f"Camera {index} could not be opened. It may be missing, or in use by another app "
                "(Teams, Zoom, a browser). Close other apps or try another index/backend.")
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # reduce driver-side latency where supported
        self._timeout = read_timeout_s
        self.info = SourceInfo(kind="camera", index=index, backend=backend,
                               width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                               nominal_fps=float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0), live=True)
        self._grab_count = 0
        self._t0: int | None = None
        self._last_t_ns = -1

    def read(self) -> Frame | None:
        deadline = time.monotonic() + self._timeout
        while True:
            if self._cap.grab():
                t = time.monotonic_ns()
                break
            if time.monotonic() > deadline:
                raise SourceUnavailableError(
                    f"Camera {self.info.index} stopped delivering frames (no frame for {self._timeout:.0f}s). "
                    "It may have been unplugged or taken by another app.")
            time.sleep(0.01)
        ok, img = self._cap.retrieve()
        if not ok or img is None:
            raise DecodeError(f"Camera {self.info.index} delivered a frame that could not be decoded.")
        if self._t0 is None:
            self._t0 = t
        t_rel = t - self._t0
        if t_rel <= self._last_t_ns:
            t_rel = self._last_t_ns + 1  # monotonic clock resolution guard
        self._last_t_ns = t_rel
        idx = self._grab_count
        self._grab_count += 1
        if self.info.width <= 0:
            self.info.height, self.info.width = img.shape[:2]
        return Frame(img, idx, t_rel)

    def close(self) -> None:
        self._cap.release()


class FlipSource:
    """Mirrors every frame left-right right after capture, BEFORE pose/hand inference and recording.

    Use it when the camera or its driver delivers a mirrored (selfie-style) picture: the stored data and the
    left/right hand labels are then correct. Frame indices, timestamps and source info are unchanged, and the
    session manifest records ``flipped_horizontal: true``.
    """

    def __init__(self, inner: FrameSource) -> None:
        self._inner = inner
        self.info = inner.info
        self.info.extra["flipped_horizontal"] = True

    def read(self) -> Frame | None:
        f = self._inner.read()
        if f is None:
            return None
        return Frame(cv2.flip(f.image_bgr, 1), f.source_frame_index, f.t_capture_ns)

    def close(self) -> None:
        self._inner.close()


def open_source(*, camera: int | None = None, video: str | None = None, backend: str = "any",
                width: int | None = None, height: int | None = None, fps: float | None = None,
                flip: bool = False) -> FrameSource:
    if (camera is None) == (video is None):
        raise ValueError("Specify exactly one of camera or video")
    src: FrameSource
    if video is not None:
        src = VideoFileSource(video)
    else:
        assert camera is not None
        src = CameraSource(camera, backend=backend, width=width, height=height, fps=fps)
    return FlipSource(src) if flip else src


def probe_cameras(max_index: int = 6, backend: str = "any") -> list[dict[str, Any]]:
    """Try indices 0..max_index-1 and report the ones that open and deliver a frame."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _BACKENDS.get(backend, cv2.CAP_ANY))
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append({"index": i, "backend": backend,
                              "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                              "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0)})
        finally:
            cap.release()
    return found
