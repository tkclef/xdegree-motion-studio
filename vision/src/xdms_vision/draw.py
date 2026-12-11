"""2D overlay: skeleton coloured by per-joint visibility, plus a HUD with FPS, drops and warnings."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .coords import mirror_image_x
from .landmarks import CONNECTIONS
from .pose.base import PoseResult

GOOD, MID, LOW = (80, 200, 80), (0, 200, 255), (60, 60, 230)  # BGR: green / amber / red


def conf_color(v: float) -> tuple[int, int, int]:
    return GOOD if v >= 0.8 else MID if v >= 0.5 else LOW


@dataclass
class Hud:
    fps_in: float = 0.0
    fps_processed: float = 0.0
    frames_dropped: int = 0
    queue_depth: int = 0
    detected: bool = False
    low_conf: list[str] = field(default_factory=list)
    recording: bool = False
    estimator_name: str = ""
    synthetic: bool = False


def draw_pose(img: np.ndarray, result: PoseResult, *, mirror: bool = False) -> np.ndarray:
    if not result.detected or result.image_landmarks is None:
        return img
    h, w = img.shape[:2]

    def px(i: int) -> tuple[int, int]:
        x, y = result.image_landmarks[i][0], result.image_landmarks[i][1]  # type: ignore[index]
        if mirror:
            x = mirror_image_x(x)
        return int(round(x * w)), int(round(y * h))

    lms = result.image_landmarks
    th = max(2, w // 400)
    for a, b in CONNECTIONS:
        v = min(lms[a][3], lms[b][3])
        cv2.line(img, px(a), px(b), conf_color(v), th, cv2.LINE_AA)
    for i, lm in enumerate(lms):
        cv2.circle(img, px(i), th + 2, conf_color(lm[3]), -1, cv2.LINE_AA)
    return img


def draw_hud(img: np.ndarray, hud: Hud) -> np.ndarray:
    lines = [
        f"in {hud.fps_in:5.1f} fps | processed {hud.fps_processed:5.1f} fps | dropped {hud.frames_dropped}"
        f" | queue {hud.queue_depth}",
        "person: DETECTED" if hud.detected else "person: NOT DETECTED",
    ]
    if hud.low_conf:
        shown = ", ".join(hud.low_conf[:6]) + (" ..." if len(hud.low_conf) > 6 else "")
        lines.append(f"low confidence: {shown}")
    if hud.synthetic:
        lines.append("SYNTHETIC TEST DATA - not real tracking")
    scale = max(0.45, img.shape[1] / 1600)
    lh = int(26 * scale / 0.6)
    pad = 8
    box_h = pad * 2 + lh * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        color = (230, 230, 230)
        if i == 1:
            color = GOOD if hud.detected else LOW
        elif text.startswith("low confidence"):
            color = MID
        elif text.startswith("SYNTHETIC"):
            color = (255, 120, 255)
        cv2.putText(img, text, (pad, pad + lh * (i + 1) - lh // 4), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1,
                    cv2.LINE_AA)
    if hud.recording:
        cx, cy = img.shape[1] - 70, box_h + 24
        cv2.circle(img, (cx, cy), 9, (0, 0, 230), -1, cv2.LINE_AA)
        cv2.putText(img, "REC", (cx + 15, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 230), 2, cv2.LINE_AA)
    return img
