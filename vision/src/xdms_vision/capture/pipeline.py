"""Capture thread + bounded queue, with the frame-drop policy from docs/architecture.md.

- Live sources (camera): queue size 2, DROP OLDEST when full (latest frame wins). Every drop is counted.
- Video files: queue size 2, the reader BLOCKS (backpressure). Zero drops, deterministic and complete.

Consumers call ``get()`` from their own (inference) thread. Errors raised by the source are re-raised
from ``get()`` so they are never swallowed.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

from .sources import Frame, FrameSource

_EOS = object()


@dataclass
class PipelineStats:
    frames_read: int = 0
    frames_dropped: int = 0
    max_queue_depth: int = 0


class CapturePipeline:
    def __init__(self, source: FrameSource, *, maxsize: int = 2, drop_oldest: bool | None = None) -> None:
        self.source = source
        self.drop_oldest = source.info.live if drop_oldest is None else drop_oldest
        self._q: queue.Queue[object] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._lock = threading.Lock()
        self.stats = PipelineStats()
        self._thread = threading.Thread(target=self._run, name="xdms-capture", daemon=True)

    def start(self) -> CapturePipeline:
        self._thread.start()
        return self

    def _put(self, item: object) -> None:
        if self.drop_oldest and item is not _EOS:
            while not self._stop.is_set():
                try:
                    self._q.put_nowait(item)
                    break
                except queue.Full:
                    try:
                        self._q.get_nowait()
                        with self._lock:
                            self.stats.frames_dropped += 1
                    except queue.Empty:
                        pass
        else:
            while not self._stop.is_set():
                try:
                    self._q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue
        with self._lock:
            self.stats.max_queue_depth = max(self.stats.max_queue_depth, self._q.qsize())

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                frame = self.source.read()
                if frame is None:
                    break
                with self._lock:
                    self.stats.frames_read += 1
                self._put(frame)
        except BaseException as e:  # surfaced to the consumer via get()
            self._error = e
        finally:
            # EOS must always get through, even if the queue is full of frames.
            while True:
                try:
                    self._q.put(_EOS, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        try:
                            self._q.get_nowait()
                        except queue.Empty:
                            pass

    def get(self, timeout: float | None = None) -> Frame | None:
        """Next frame, or None at end of stream / after stop(). Re-raises source errors."""
        item = self._q.get(timeout=timeout)
        if item is _EOS:
            if self._error is not None:
                raise self._error
            return None
        assert isinstance(item, Frame)
        return item

    def queue_depth(self) -> int:
        return self._q.qsize()

    def stop(self) -> None:
        self._stop.set()
        # Drain so the capture thread can post EOS and exit.
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=3.0)
        self.source.close()
