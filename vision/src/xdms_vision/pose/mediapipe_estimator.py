"""MediaPipe Pose Landmarker backend (Tasks API).

The legacy ``mp.solutions.pose`` API is absent from current MediaPipe releases, so this uses
``mediapipe.tasks.python.vision.PoseLandmarker`` in VIDEO mode (synchronous, timestamped).
Model files (.task) are NOT downloaded at runtime: see vision/models/README.md.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from ..capture.sources import sha256_file
from ..coords import mediapipe_world_to_canonical
from ..errors import ModelLoadError
from ..landmarks import NUM_LANDMARKS
from .base import EstimatorInfo, PoseResult, Row

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")


def default_model_path(variant: str) -> str:
    return os.path.abspath(os.path.join(DEFAULT_MODEL_DIR, f"pose_landmarker_{variant}.task"))


class MediaPipePoseEstimator:
    def __init__(self, *, model_path: str | None = None, variant: str = "full",
                 min_detection_confidence: float = 0.5, min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5) -> None:
        if variant not in ("lite", "full", "heavy"):
            raise ModelLoadError(f"Unknown model variant '{variant}' (use lite, full or heavy).")
        path = os.path.abspath(model_path or default_model_path(variant))
        if not os.path.isfile(path):
            raise ModelLoadError(
                f"Pose model not found: {path}\n"
                f"Download pose_landmarker_{variant}.task from the MediaPipe Pose Landmarker model page "
                "and place it in vision/models/ (see vision/models/README.md), or pass --model PATH.")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as mpv
        except Exception as e:  # pragma: no cover - environment specific
            raise ModelLoadError(f"MediaPipe could not be imported: {e}") from e
        try:
            options = mpv.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=path),
                running_mode=mpv.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_segmentation_masks=False,
            )
            self._landmarker = mpv.PoseLandmarker.create_from_options(options)
        except Exception as e:
            raise ModelLoadError(f"Pose model failed to load from {path}: {e}") from e
        self._mp = mp
        self._last_ts_ms = -1
        self.info = EstimatorInfo(name="mediapipe_pose_landmarker", model_file=os.path.basename(path),
                                  model_sha256=sha256_file(path), library_version=mp.__version__,
                                  variant=variant)

    def estimate(self, image_bgr: np.ndarray, t_capture_ns: int) -> PoseResult:
        # MediaPipe requires strictly increasing integer-millisecond timestamps.
        ts_ms = t_capture_ns // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(image, ts_ms)
        if not res.pose_landmarks:
            return PoseResult.none()
        img = res.pose_landmarks[0]
        wld = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
        if len(img) != NUM_LANDMARKS or (wld is not None and len(wld) != NUM_LANDMARKS):
            return PoseResult.none()
        img_rows: list[Row] = [(lm.x, lm.y, lm.z, _c(lm.visibility), _c(lm.presence)) for lm in img]
        world_rows: list[Row] | None = None
        if wld is not None:
            world_rows = [(*mediapipe_world_to_canonical((lm.x, lm.y, lm.z)), _c(lm.visibility), _c(lm.presence))
                          for lm in wld]
        if world_rows is None:
            return PoseResult.none()
        return PoseResult(True, img_rows, world_rows)

    def close(self) -> None:
        self._landmarker.close()


def _c(v: float | None) -> float:
    """Clamp confidence to [0,1]; a missing value is reported as 0 (unknown), never as confident."""
    if v is None:
        return 0.0
    return float(min(1.0, max(0.0, v)))
