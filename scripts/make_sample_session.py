"""Regenerates shared/sample_sessions/synthetic_wave.xdms (golden SYNTHETIC session for tests and the
desktop app). Not real capture: it is produced by the test-only synthetic estimator from a fixed clock."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vision" / "src"))

from xdms_vision.pose.synthetic import SyntheticPoseEstimator  # noqa: E402
from xdms_vision.serialization.records import make_frame_record  # noqa: E402
from xdms_vision.serialization.session import SessionWriter  # noqa: E402

OUT = ROOT / "shared" / "sample_sessions" / "synthetic_wave.xdms"
FPS, N = 30.0, 90  # 3 seconds


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    est = SyntheticPoseEstimator(dropout_every=30)  # a few "no person" frames to exercise null handling
    img = np.zeros((720, 1280, 3), np.uint8)
    src = {"kind": "video", "path": "(synthetic)", "width": 1280, "height": 720, "nominal_fps": FPS,
           "frame_count": N}
    w = SessionWriter(OUT, source=src, estimator=est.info.to_manifest(), session_id="sample-synthetic-wave")
    w.manifest["created_utc"] = "2026-12-01T00:00:00Z"  # deterministic output
    for i in range(N):
        t = round(i * 1e9 / FPS)
        w.write(make_frame_record(frame_index=i, source_frame_index=i, t_capture_ns=t, result=est.estimate(img, t)))
    w.close(frames_dropped=0)
    print(f"wrote {OUT} ({N} frames)")


if __name__ == "__main__":
    main()
