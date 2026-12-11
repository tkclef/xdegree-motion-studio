"""End-to-end CLI tests (headless). Exercise the real pipeline, overlay and recording."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from xdms_vision.draw import Hud, draw_hud, draw_pose
from xdms_vision.pose.synthetic import SyntheticPoseEstimator
from xdms_vision.prototype import main
from xdms_vision.serialization.session import load_session


def test_headless_synthetic_run_records_valid_session(video_30, tmp_path, capsys):
    out = tmp_path / "sessions"
    code = main(["--video", str(video_30), "--estimator", "synthetic", "--no-display", "--record", str(out),
                 "--take", "smoke", "--summary-json", "-"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames_processed"] == 30 and summary["frames_dropped"] == 0
    assert len(summary["sessions"]) == 1
    s = load_session(summary["sessions"][0])
    assert s.status == "complete" and len(s.frames) == 30
    assert s.manifest["source"]["kind"] == "video" and len(s.manifest["source"]["sha256"]) == 64
    assert s.manifest["estimator"]["name"] == "synthetic_test_generator"
    assert Path(summary["sessions"][0]).name.endswith("_smoke.xdms")


def test_max_frames(video_30, capsys):
    assert main(["--video", str(video_30), "--estimator", "synthetic", "--no-display", "--max-frames", "7",
                 "--summary-json", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["frames_processed"] == 7


def test_missing_model_exit_4(video_30, tmp_path, capsys):
    code = main(["--video", str(video_30), "--model", str(tmp_path / "x.task"), "--no-display"])
    assert code == 4
    assert "MODEL_LOAD_FAILED" in capsys.readouterr().err


def test_missing_video_exit_3(tmp_path, capsys):
    assert main(["--video", str(tmp_path / "nope.mp4"), "--estimator", "synthetic", "--no-display"]) == 3
    assert "SOURCE_UNAVAILABLE" in capsys.readouterr().err


def test_corrupt_video_exit_5(corrupt_video, capsys):
    assert main(["--video", str(corrupt_video), "--estimator", "synthetic", "--no-display"]) == 5
    assert "DECODE_ERROR" in capsys.readouterr().err


def test_missing_camera_exit_3(capsys):
    assert main(["--camera", "97", "--estimator", "synthetic", "--no-display"]) == 3
    assert "could not be opened" in capsys.readouterr().err


def test_errors_are_messages_not_tracebacks(tmp_path):
    r = subprocess.run([sys.executable, "-m", "xdms_vision.prototype", "--video", str(tmp_path / "n.mp4"),
                        "--estimator", "synthetic", "--no-display"], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1] / "src")
    assert r.returncode == 3 and "Traceback" not in r.stderr and "ERROR [SOURCE_UNAVAILABLE]" in r.stderr


def test_overlay_draws_without_error():
    img = np.zeros((240, 320, 3), np.uint8)
    res = SyntheticPoseEstimator().estimate(img, 0)
    draw_pose(img, res, mirror=True)
    draw_hud(img, Hud(fps_in=30, fps_processed=29, frames_dropped=2, detected=True,
                      low_conf=["left_heel"], recording=True, synthetic=True))
    assert img.any()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGINT delivery; on Windows press Ctrl-C manually")
def test_ctrl_c_finalises_session_as_interrupted(tmp_path):
    import signal
    import time

    from conftest import make_video
    clip = make_video(tmp_path / "long.avi", frames=4000, fps=30.0, size=(320, 240))
    out = tmp_path / "rec"
    p = subprocess.Popen([sys.executable, "-m", "xdms_vision.prototype", "--video", str(clip), "--estimator",
                          "synthetic", "--no-display", "--record", str(out)],
                         cwd=Path(__file__).resolve().parents[1] / "src", stderr=subprocess.PIPE, text=True)
    time.sleep(0.6)
    p.send_signal(signal.SIGINT)
    _, err = p.communicate(timeout=10)
    assert p.returncode == 130, err
    (session,) = list(out.iterdir())
    s = load_session(session)
    assert s.status == "interrupted" and s.manifest["status"] == "interrupted" and len(s.frames) > 0
