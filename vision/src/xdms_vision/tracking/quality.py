"""Tracking-quality metrics: FPS (rolling window), low-confidence joints, detection rate."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

from ..landmarks import BODY_JOINTS, NAMES
from ..pose.base import PoseResult


class FpsMeter:
    """Events per second over a rolling time window. ``clock`` is injectable for tests."""

    def __init__(self, window_s: float = 1.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.window_s = window_s
        self._clock = clock
        self._t: deque[float] = deque()

    def tick(self) -> None:
        now = self._clock()
        self._t.append(now)
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self._t and now - self._t[0] > self.window_s:
            self._t.popleft()

    @property
    def fps(self) -> float:
        now = self._clock()
        self._trim(now)
        if len(self._t) < 2:
            return 0.0
        span = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / span if span > 0 else 0.0


def low_confidence_joints(result: PoseResult, threshold: float = 0.5) -> list[str]:
    """Body joints whose visibility is below threshold. Empty when not detected (see 'detected' instead)."""
    if not result.detected or result.image_landmarks is None:
        return []
    return [NAMES[i] for i in BODY_JOINTS if result.image_landmarks[i][3] < threshold]


class QualityTracker:
    def __init__(self, threshold: float = 0.5, clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold = threshold
        self.processed_fps = FpsMeter(clock=clock)
        self.frames = 0
        self.detected = 0
        self.last_low_conf: list[str] = []
        self.last_detected = False

    def update(self, result: PoseResult) -> None:
        self.frames += 1
        self.processed_fps.tick()
        self.last_detected = result.detected
        if result.detected:
            self.detected += 1
        self.last_low_conf = low_confidence_joints(result, self.threshold)

    @property
    def detection_rate(self) -> float:
        return self.detected / self.frames if self.frames else 0.0
