"""Frame records: the unit stored in frames.ndjson and sent as the pose_result IPC payload."""

from __future__ import annotations

import math
from typing import Any

from ..landmarks import NUM_LANDMARKS
from ..pose.base import PoseResult
from .schemas import FRAME, first_error

ROUND = 6  # decimal places stored (micrometre / 1e-6 normalized); keeps files compact


def _rows(rows: list[Any] | None) -> list[list[float]] | None:
    if rows is None:
        return None
    return [[round(float(v), ROUND) for v in r] for r in rows]


def make_frame_record(*, frame_index: int, source_frame_index: int, t_capture_ns: int,
                      result: PoseResult, t_processed_ns: int | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "frame_index": int(frame_index),
        "source_frame_index": int(source_frame_index),
        "t_capture_ns": int(t_capture_ns),
        "detected": bool(result.detected),
        "image_landmarks": _rows(result.image_landmarks) if result.detected else None,
        "world_landmarks": _rows(result.world_landmarks) if result.detected else None,
    }
    if t_processed_ns is not None:
        rec["t_processed_ns"] = int(t_processed_ns)
    return rec


def validate_frame_record(rec: Any) -> str | None:
    """Return a human-readable problem description, or None if valid. Schema + finiteness."""
    err = first_error(FRAME, rec)
    if err:
        return err
    for key in ("image_landmarks", "world_landmarks"):
        rows = rec.get(key)
        if rows is None:
            continue
        if len(rows) != NUM_LANDMARKS:
            return f"{key}: expected {NUM_LANDMARKS} rows, got {len(rows)}"
        for i, r in enumerate(rows):
            if not all(math.isfinite(v) for v in r):
                return f"{key}/{i}: non-finite value"
    return None


def record_to_result(rec: dict[str, Any]) -> PoseResult:
    if not rec["detected"]:
        return PoseResult.none()
    return PoseResult(True, [tuple(r) for r in rec["image_landmarks"]],  # type: ignore[misc]
                      [tuple(r) for r in rec["world_landmarks"]])
