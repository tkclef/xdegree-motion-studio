import os
from pathlib import Path

import numpy as np
import pytest

from xdms_vision.errors import ModelLoadError
from xdms_vision.pose import create_estimator
from xdms_vision.pose.base import PoseResult
from xdms_vision.pose.synthetic import SyntheticPoseEstimator
from xdms_vision.tracking.quality import FpsMeter, QualityTracker, low_confidence_joints


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_fps_meter_rolling_window():
    c = FakeClock()
    m = FpsMeter(window_s=1.0, clock=c)
    for _ in range(31):
        m.tick()
        c.t += 1 / 30
    c.t -= 1 / 30
    assert m.fps == pytest.approx(30.0, rel=0.05)
    c.t += 5  # idle: old ticks fall out of the window
    assert m.fps == 0.0


def test_low_confidence_and_quality():
    res = SyntheticPoseEstimator().estimate(np.zeros((240, 320, 3), np.uint8), 0)
    assert low_confidence_joints(res) == ["left_heel", "left_foot_index"]
    assert low_confidence_joints(PoseResult.none()) == []
    q = QualityTracker(clock=FakeClock())
    q.update(res)
    q.update(PoseResult.none())
    assert q.frames == 2 and q.detection_rate == 0.5 and not q.last_detected


def test_synthetic_estimator_shape_and_coordinates():
    est = SyntheticPoseEstimator()
    res = est.estimate(np.zeros((480, 640, 3), np.uint8), 1_000_000_000)
    assert res.detected and len(res.image_landmarks) == 33
    nose, l_ankle = res.world_landmarks[0], res.world_landmarks[27]
    assert nose[1] > 0 > l_ankle[1]  # canonical +Y up: head above hips above feet
    assert res.image_landmarks[0][1] < res.image_landmarks[27][1]  # image +y down
    assert est.info.name == "synthetic_test_generator"


def test_mediapipe_missing_model_is_clear(tmp_path):
    with pytest.raises(ModelLoadError, match="Pose model not found"):
        create_estimator("mediapipe", model_path=str(tmp_path / "nope.task"))


def test_mediapipe_garbage_model_fails_to_load(tmp_path):
    bad = tmp_path / "bad.task"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError, match="failed to load"):
        create_estimator("mediapipe", model_path=str(bad))


# ---- Real-model tests: run only when a model (and optionally a person clip) is available ----------
MODEL = os.environ.get("XDMS_POSE_MODEL") or str(
    Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_full.task")
CLIP = os.environ.get("XDMS_TEST_VIDEO")


@pytest.mark.skipif(not os.path.isfile(MODEL), reason="pose model not available (see vision/models/README.md)")
def test_mediapipe_runs_on_blank_frame_without_inventing_a_person():
    est = create_estimator("mediapipe", model_path=MODEL)
    try:
        res = est.estimate(np.zeros((480, 640, 3), np.uint8), 0)
        assert res.detected is False and res.world_landmarks is None
        assert len(est.info.model_sha256) == 64
    finally:
        est.close()


@pytest.mark.skipif(not (os.path.isfile(MODEL) and CLIP and os.path.isfile(CLIP)),
                    reason="needs XDMS_TEST_VIDEO (clip with one person) and the pose model")
def test_mediapipe_detects_person_in_clip():
    from xdms_vision.capture.sources import VideoFileSource
    est = create_estimator("mediapipe", model_path=MODEL)
    src = VideoFileSource(CLIP)
    detected = total = 0
    try:
        while (f := src.read()) is not None and total < 90:
            r = est.estimate(f.image_bgr, f.t_capture_ns)
            total += 1
            detected += r.detected
            if r.detected:
                assert all(0.0 <= row[3] <= 1.0 for row in r.image_landmarks)
    finally:
        src.close()
        est.close()
    assert total > 0 and detected / total > 0.5
