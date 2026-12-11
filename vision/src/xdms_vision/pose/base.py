"""Pose estimator interface. Backends live behind this so the model can be swapped without UI changes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

Row = tuple[float, float, float, float, float]  # x, y, z, visibility, presence


@dataclass(frozen=True)
class PoseResult:
    """One frame's estimate. Both lists are None when no person was detected (never invented).

    image_landmarks: normalized image coords, unmirrored; z = relative depth (unitless).
    world_landmarks: CANONICAL xDMS frame (see coords.py) — already converted by the backend. Estimated.
    """

    detected: bool
    image_landmarks: list[Row] | None
    world_landmarks: list[Row] | None

    @staticmethod
    def none() -> PoseResult:
        return PoseResult(False, None, None)


@dataclass(frozen=True)
class EstimatorInfo:
    name: str
    model_file: str
    model_sha256: str
    library_version: str
    variant: str | None = None

    def to_manifest(self) -> dict[str, str]:
        d = {"name": self.name, "model_file": self.model_file, "model_sha256": self.model_sha256,
             "library_version": self.library_version}
        if self.variant:
            d["variant"] = self.variant
        return d


class PoseEstimator(Protocol):
    info: EstimatorInfo

    def estimate(self, image_bgr: np.ndarray, t_capture_ns: int) -> PoseResult:
        """Estimate pose for one frame. t_capture_ns must be strictly increasing across calls."""

    def close(self) -> None: ...
