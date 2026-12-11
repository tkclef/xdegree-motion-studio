import json

import numpy as np
import pytest

from xdms_vision.errors import SessionFormatError
from xdms_vision.pose.base import PoseResult
from xdms_vision.pose.synthetic import SyntheticPoseEstimator
from xdms_vision.serialization.records import make_frame_record
from xdms_vision.serialization.session import FRAMES_FILE, MANIFEST_FILE, SessionWriter, load_session

SRC = {"kind": "video", "path": "clip.mp4", "width": 320, "height": 240, "nominal_fps": 30.0}


def _write(d, n=10, *, close=True, dropout=0):
    est = SyntheticPoseEstimator(dropout_every=dropout)
    img = np.zeros((240, 320, 3), np.uint8)
    w = SessionWriter(d, source=SRC, estimator=est.info.to_manifest())
    for i in range(n):
        t = i * 33_333_333
        w.write(make_frame_record(frame_index=i, source_frame_index=i * 2, t_capture_ns=t,
                                  result=est.estimate(img, t)))
    if close:
        w.close(frames_dropped=0, mean_processing_fps=30.0)
    return w


def test_save_reopen_replay(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 12, dropout=4)
    s = load_session(d)
    assert s.status == "complete" and not s.warnings
    assert len(s.frames) == 12
    assert s.manifest["stats"]["frame_count"] == 12
    assert s.manifest["stats"]["detected_count"] == 9  # every 4th frame reports no person
    assert s.manifest["coordinates"]["world_3d"] == "estimated_monocular"
    ts = [f["t_capture_ns"] for f in s.frames]
    assert ts == sorted(ts) and len(set(ts)) == len(ts)


def test_writer_rejects_non_monotonic_timestamp(tmp_path):
    w = _write(tmp_path / "s.xdms", 3, close=False)
    bad = make_frame_record(frame_index=3, source_frame_index=99, t_capture_ns=1, result=PoseResult.none())
    with pytest.raises(SessionFormatError, match="t_capture_monotonic"):
        w.write(bad)


def test_writer_rejects_index_gap(tmp_path):
    w = _write(tmp_path / "s.xdms", 2, close=False)
    with pytest.raises(SessionFormatError, match="frame_index_contiguous"):
        w.write(make_frame_record(frame_index=5, source_frame_index=50, t_capture_ns=10**12,
                                  result=PoseResult.none()))


def test_truncated_tail_recovers_as_interrupted(tmp_path):
    d = tmp_path / "s.xdms"
    w = _write(d, 5, close=False)
    w._frames.write('{"frame_index":5,"source_fr')  # simulate crash mid-line
    w._frames.flush()
    s = load_session(d)
    assert s.status == "interrupted" and len(s.frames) == 5
    assert any("incomplete final line" in m for m in s.warnings)


def test_never_finalised_is_interrupted(tmp_path):
    d = tmp_path / "s.xdms"
    w = _write(d, 4, close=False)
    w._frames.flush()
    s = load_session(d)
    assert s.status == "interrupted" and len(s.frames) == 4


def test_context_manager_marks_interrupted_on_error(tmp_path):
    d = tmp_path / "s.xdms"
    est = SyntheticPoseEstimator()
    with pytest.raises(RuntimeError), SessionWriter(d, source=SRC, estimator=est.info.to_manifest()):
        raise RuntimeError("boom")
    assert json.loads((d / MANIFEST_FILE).read_text())["status"] == "interrupted"


def _edit_line(d, n, fn):
    p = d / FRAMES_FILE
    lines = p.read_text().splitlines()
    rec = json.loads(lines[n])
    fn(rec)
    lines[n] = json.dumps(rec)
    p.write_text("\n".join(lines) + "\n")


def test_reader_rejects_non_monotonic_with_line_number(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 6)
    _edit_line(d, 3, lambda r: r.update(t_capture_ns=0))
    with pytest.raises(SessionFormatError) as ei:
        load_session(d)
    assert ":4" in str(ei.value) and "t_capture_monotonic" in str(ei.value)


def test_reader_rejects_wrong_row_count(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 3)
    _edit_line(d, 0, lambda r: r["world_landmarks"].pop())
    with pytest.raises(SessionFormatError, match=r"frames.ndjson:1"):
        load_session(d)


def test_reader_rejects_garbage_mid_file(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 3)
    p = d / FRAMES_FILE
    lines = p.read_text().splitlines()
    lines[1] = "{not json"
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(SessionFormatError, match=r":2.*json"):
        load_session(d)


def test_reader_rejects_unknown_schema_version(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 2)
    m = json.loads((d / MANIFEST_FILE).read_text())
    m["schema"] = "xdms.session/99"
    (d / MANIFEST_FILE).write_text(json.dumps(m))
    with pytest.raises(SessionFormatError, match="schema_version"):
        load_session(d)


def test_reader_rejects_frame_count_mismatch(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 4)
    m = json.loads((d / MANIFEST_FILE).read_text())
    m["stats"]["frame_count"] = 7
    (d / MANIFEST_FILE).write_text(json.dumps(m))
    with pytest.raises(SessionFormatError, match="frame_count_matches"):
        load_session(d)


def test_reader_missing_folder_and_manifest(tmp_path):
    with pytest.raises(SessionFormatError, match="not found"):
        load_session(tmp_path / "nope")
    (tmp_path / "empty.xdms").mkdir()
    with pytest.raises(SessionFormatError, match="manifest.json missing"):
        load_session(tmp_path / "empty.xdms")


def test_writer_refuses_non_empty_dir(tmp_path):
    d = tmp_path / "s.xdms"
    _write(d, 1)
    with pytest.raises(SessionFormatError, match="not empty"):
        SessionWriter(d, source=SRC, estimator=SyntheticPoseEstimator().info.to_manifest())


def test_golden_sample_session_loads():
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "shared" / "sample_sessions" / "synthetic_wave.xdms"
    s = load_session(d)
    assert s.status == "complete" and len(s.frames) == 90
    assert s.manifest["estimator"]["name"] == "synthetic_test_generator"
    assert sum(not f["detected"] for f in s.frames) == 3
