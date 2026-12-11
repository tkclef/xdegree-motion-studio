"""TEST-ONLY synthetic pose generator. It does NOT look at the image.

It produces a deterministic, plausible waving skeleton from the timestamp so the pipeline, recording,
overlay and tests can run without a model file. Sessions it creates are labelled
``estimator.name = "synthetic_test_generator"`` and must never be mistaken for real capture.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .. import __version__
from ..landmarks import INDEX, NUM_LANDMARKS
from .base import EstimatorInfo, PoseResult, Row

# Canonical metres (Y up, +Z toward camera), hip-midpoint origin. Rest pose, arms down.
_REST = {
    "nose": (0.0, 0.62, 0.08), "left_eye_inner": (0.015, 0.66, 0.07), "left_eye": (0.03, 0.66, 0.07),
    "left_eye_outer": (0.045, 0.66, 0.06), "right_eye_inner": (-0.015, 0.66, 0.07),
    "right_eye": (-0.03, 0.66, 0.07), "right_eye_outer": (-0.045, 0.66, 0.06),
    "left_ear": (0.075, 0.64, 0.0), "right_ear": (-0.075, 0.64, 0.0),
    "mouth_left": (0.025, 0.58, 0.07), "mouth_right": (-0.025, 0.58, 0.07),
    "left_shoulder": (0.18, 0.45, 0.0), "right_shoulder": (-0.18, 0.45, 0.0),
    "left_elbow": (0.22, 0.17, 0.0), "right_elbow": (-0.22, 0.17, 0.0),
    "left_wrist": (0.24, -0.08, 0.02), "right_wrist": (-0.24, -0.08, 0.02),
    "left_pinky": (0.25, -0.15, 0.02), "right_pinky": (-0.25, -0.15, 0.02),
    "left_index": (0.24, -0.16, 0.03), "right_index": (-0.24, -0.16, 0.03),
    "left_thumb": (0.22, -0.13, 0.04), "right_thumb": (-0.22, -0.13, 0.04),
    "left_hip": (0.10, 0.0, 0.0), "right_hip": (-0.10, 0.0, 0.0),
    "left_knee": (0.11, -0.43, 0.02), "right_knee": (-0.11, -0.43, 0.02),
    "left_ankle": (0.11, -0.84, 0.0), "right_ankle": (-0.11, -0.84, 0.0),
    "left_heel": (0.11, -0.88, -0.04), "right_heel": (-0.11, -0.88, -0.04),
    "left_foot_index": (0.12, -0.90, 0.10), "right_foot_index": (-0.12, -0.90, 0.10),
}


class SyntheticPoseEstimator:
    def __init__(self, *, wave_hz: float = 0.5, dropout_every: int = 0) -> None:
        self.wave_hz = wave_hz
        self.dropout_every = dropout_every  # e.g. 10 => every 10th call reports "no person"
        self._calls = 0
        self.info = EstimatorInfo(name="synthetic_test_generator", model_file="(none)",
                                  model_sha256=hashlib.sha256(b"xdms-synthetic-v1").hexdigest(),
                                  library_version=__version__, variant=None)

    def pose_at(self, t_ns: int) -> list[tuple[float, float, float]]:
        pts = {k: np.array(v, dtype=float) for k, v in _REST.items()}
        t = t_ns / 1e9
        # Raise the performer's right arm and wave it about the shoulder.
        sh = pts["right_shoulder"]
        up = math.radians(150 + 25 * math.sin(2 * math.pi * self.wave_hz * t))
        for name, length in (("right_elbow", 0.28), ("right_wrist", 0.53), ("right_index", 0.61),
                             ("right_pinky", 0.60), ("right_thumb", 0.57)):
            pts[name] = sh + length * np.array([-math.sin(up), -math.cos(up), 0.03])
        order = sorted(INDEX, key=lambda n: INDEX[n])
        return [(float(pts[n][0]), float(pts[n][1]), float(pts[n][2])) for n in order]

    def estimate(self, image_bgr: np.ndarray, t_capture_ns: int) -> PoseResult:
        self._calls += 1
        if self.dropout_every and self._calls % self.dropout_every == 0:
            return PoseResult.none()
        world = self.pose_at(t_capture_ns)
        h, w = image_bgr.shape[:2]
        scale = 0.38 * h  # pixels per metre: waving hand to feet fits below the HUD
        world_rows: list[Row] = []
        img_rows: list[Row] = []
        for i, (x, y, z) in enumerate(world):
            vis = 0.35 if i in (INDEX["left_heel"], INDEX["left_foot_index"]) else 0.97  # exercise low-conf UI
            world_rows.append((x, y, z, vis, 0.99))
            # Simple orthographic projection; image +y is down, image is unmirrored (performer's right = image left).
            img_rows.append((0.5 + (x * scale) / w, 0.60 - (y * scale) / h, -z, vis, 0.99))
        assert len(world_rows) == NUM_LANDMARKS
        return PoseResult(True, img_rows, world_rows)

    def close(self) -> None:
        pass
