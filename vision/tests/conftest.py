from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def make_video(path: Path, *, frames: int = 30, fps: float = 30.0, size: tuple[int, int] = (320, 240),
               fourcc: str = "MJPG") -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert w.isOpened(), "OpenCV could not create a test video"
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.putText(img, str(i), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(img)
    w.release()
    return path


@pytest.fixture
def video_30(tmp_path: Path) -> Path:
    return make_video(tmp_path / "clip30.avi", frames=30, fps=30.0)


@pytest.fixture
def corrupt_video(tmp_path: Path) -> Path:
    p = tmp_path / "corrupt.mp4"
    p.write_bytes(b"\x00\x01not a video" * 200)
    return p
