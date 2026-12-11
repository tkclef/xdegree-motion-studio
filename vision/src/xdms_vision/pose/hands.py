"""Hand estimators. A separate subsystem from body pose, with its own confidence and hand identity.

Handedness: MediaPipe labels hands assuming a MIRRORED (selfie) image. Our frames are NOT mirrored, so
the labels are swapped here: ``"left"`` / ``"right"`` always mean the PERFORMER'S own left / right hand.
(Verify once with your own hand: raise your right hand and check the label in the overlay.)

World landmarks: metres, origin near the hand's centre (NOT body-relative), converted to the canonical axes
(see coords.py). Estimated from one RGB camera; finger-joint depth is a guess.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .. import __version__
from ..capture.sources import sha256_file
from ..coords import mediapipe_world_to_canonical
from ..errors import ModelLoadError
from ..hand_landmarks import NUM_HAND_LANDMARKS
from .base import EstimatorInfo

Point = tuple[float, float, float]
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")


def default_hand_model_path() -> str:
    return os.path.abspath(os.path.join(DEFAULT_MODEL_DIR, "hand_landmarker.task"))


@dataclass(frozen=True)
class Hand:
    handedness: str  # "left" | "right" (performer's own hand)
    score: float  # handedness/detection confidence in [0,1]
    image_landmarks: list[Point]  # 21 x (x, y, z_rel); normalized image coords, unmirrored
    world_landmarks: list[Point]  # 21 x (x, y, z) canonical metres, hand-centred, estimated


@dataclass(frozen=True)
class HandResult:
    hands: list[Hand]  # empty when no hand is detected (never invented)


def performer_side(mediapipe_label: str) -> str:
    """Swap MediaPipe's mirrored-image handedness into the performer's own side."""
    lab = mediapipe_label.strip().lower()
    if lab == "left":
        return "right"
    if lab == "right":
        return "left"
    raise ValueError(f"Unexpected handedness label '{mediapipe_label}'")


class HandEstimator(Protocol):
    info: EstimatorInfo

    def estimate(self, image_bgr: np.ndarray, t_capture_ns: int) -> HandResult: ...

    def close(self) -> None: ...


class MediaPipeHandEstimator:
    def __init__(self, *, model_path: str | None = None, num_hands: int = 2,
                 min_detection_confidence: float = 0.5, min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5) -> None:
        path = os.path.abspath(model_path or default_hand_model_path())
        if not os.path.isfile(path):
            raise ModelLoadError(
                f"Hand model not found: {path}\n"
                "Download hand_landmarker.task from the MediaPipe Hand Landmarker model page and place it in "
                "vision/models/ (see vision/models/README.md), or pass --hand-model PATH.")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as mpv
        except Exception as e:  # pragma: no cover - environment specific
            raise ModelLoadError(f"MediaPipe could not be imported: {e}") from e
        try:
            options = mpv.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=path),
                running_mode=mpv.RunningMode.VIDEO, num_hands=num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence)
            self._landmarker = mpv.HandLandmarker.create_from_options(options)
        except Exception as e:
            raise ModelLoadError(f"Hand model failed to load from {path}: {e}") from e
        self._mp = mp
        self._last_ts_ms = -1
        self.info = EstimatorInfo(name="mediapipe_hand_landmarker", model_file=os.path.basename(path),
                                  model_sha256=sha256_file(path), library_version=mp.__version__)

    def estimate(self, image_bgr: np.ndarray, t_capture_ns: int) -> HandResult:
        ts_ms = t_capture_ns // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(image, ts_ms)
        hands: list[Hand] = []
        n = len(res.hand_landmarks)
        for i in range(n):
            img = res.hand_landmarks[i]
            wld = res.hand_world_landmarks[i] if i < len(res.hand_world_landmarks) else None
            cat = res.handedness[i][0] if i < len(res.handedness) and res.handedness[i] else None
            if wld is None or cat is None or len(img) != NUM_HAND_LANDMARKS or len(wld) != NUM_HAND_LANDMARKS:
                continue
            hands.append(Hand(
                handedness=performer_side(cat.category_name or ""),
                score=float(min(1.0, max(0.0, cat.score or 0.0))),
                image_landmarks=[(float(p.x), float(p.y), float(p.z)) for p in img],
                world_landmarks=[mediapipe_world_to_canonical((p.x, p.y, p.z)) for p in wld]))
        hands.sort(key=lambda h: h.handedness)  # stable order: left, right
        return HandResult(hands)

    def close(self) -> None:
        self._landmarker.close()


class SyntheticHandEstimator:
    """TEST-ONLY: two animated, fake hands (ignores the image). Not tracking."""

    def __init__(self) -> None:
        self.info = EstimatorInfo(name="synthetic_hand_test_generator", model_file="(none)",
                                  model_sha256="0" * 64, library_version=__version__)

    @staticmethod
    def _hand_points(curl: float) -> list[Point]:
        """Rest hand in metres (palm facing camera, fingers up, +y up). ``curl`` in [0,1] bends fingers."""
        pts: list[Point] = [(0.0, 0.0, 0.0)]
        base_x = {"thumb": -0.03, "index": -0.025, "middle": 0.0, "ring": 0.022, "pinky": 0.042}
        seg = {"thumb": (0.04, 0.03, 0.025), "index": (0.04, 0.025, 0.02), "middle": (0.044, 0.028, 0.022),
               "ring": (0.04, 0.026, 0.02), "pinky": (0.032, 0.02, 0.018)}
        for name in ("thumb", "index", "middle", "ring", "pinky"):
            x = base_x[name]
            y = 0.02 if name == "thumb" else 0.085
            z = 0.0
            ang = math.radians(35) if name == "thumb" else 0.0
            pts.append((x, y, z))
            for k, length in enumerate(seg[name]):
                ang += curl * math.radians(60 + 10 * k)
                x += -length * math.sin(ang) * (1 if name == "thumb" else 0.1)
                y += length * math.cos(ang)
                z += length * math.sin(ang) * (0 if name == "thumb" else 1)
                pts.append((x, y, z))
        return pts

    def estimate(self, image_bgr: np.ndarray, t_capture_ns: int) -> HandResult:
        t = t_capture_ns / 1e9
        h, w = image_bgr.shape[:2]
        scale = 1.8 * h  # px per metre: a hand ~ 0.18 m tall -> ~ a third of frame height
        hands: list[Hand] = []
        for side, cx, phase in (("right", 0.30, 0.0), ("left", 0.70, math.pi)):
            curl = 0.5 + 0.5 * math.sin(2 * math.pi * 0.7 * t + phase)
            world = self._hand_points(curl)
            img = [(cx + (x * scale) / w, 0.75 - (y * scale) / h, -z) for x, y, z in world]
            hands.append(Hand(side, 0.99, img, [(x, y, z) for x, y, z in world]))
        hands.sort(key=lambda hd: hd.handedness)
        return HandResult(hands)

    def close(self) -> None:
        pass


def create_hand_estimator(kind: str, *, model_path: str | None = None) -> HandEstimator:
    if kind == "mediapipe":
        return MediaPipeHandEstimator(model_path=model_path)
    if kind == "synthetic":
        return SyntheticHandEstimator()
    raise ValueError(f"Unknown hand estimator '{kind}'")
