import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from xdms_vision.errors import ModelLoadError, SessionFormatError
from xdms_vision.hand_landmarks import CONNECTIONS, FINGERS, NAMES, NUM_HAND_LANDMARKS
from xdms_vision.pose.hands import (
    HandResult,
    SyntheticHandEstimator,
    create_hand_estimator,
    performer_side,
)
from xdms_vision.prototype import main
from xdms_vision.serialization.hands import (
    HANDS_FILE,
    HandsWriter,
    load_hands,
    make_hand_record,
    validate_hand_record,
)
from xdms_vision.serialization.session import load_session

IMG = np.zeros((480, 640, 3), np.uint8)


def test_hand_landmark_set():
    assert NUM_HAND_LANDMARKS == 21 and len(set(NAMES)) == 21
    assert all(0 <= a < 21 and 0 <= b < 21 for a, b in CONNECTIONS)
    assert sorted(i for idx in FINGERS.values() for i in idx) == list(range(1, 21))


def test_handedness_is_swapped_for_unmirrored_images():
    assert performer_side("Left") == "right" and performer_side("Right") == "left"
    with pytest.raises(ValueError):
        performer_side("both")


def test_synthetic_hands_shape_and_animation():
    est = SyntheticHandEstimator()
    a = est.estimate(IMG, 0)
    b = est.estimate(IMG, 500_000_000)
    assert [h.handedness for h in a.hands] == ["left", "right"]
    for h in a.hands:
        assert len(h.image_landmarks) == 21 and len(h.world_landmarks) == 21
        assert all(math.isfinite(v) for p in h.world_landmarks for v in p)
    assert a.hands[0].world_landmarks[8] != b.hands[0].world_landmarks[8]  # fingers move over time
    assert est.info.name == "synthetic_hand_test_generator"


def test_record_roundtrip_and_validation():
    res = SyntheticHandEstimator().estimate(IMG, 0)
    rec = make_hand_record(frame_index=0, t_capture_ns=0, result=res)
    assert validate_hand_record(json.loads(json.dumps(rec))) is None
    empty = make_hand_record(frame_index=1, t_capture_ns=33, result=HandResult([]))
    assert empty["hands"] == [] and validate_hand_record(empty) is None
    short = json.loads(json.dumps(rec))
    short["hands"][0]["world_landmarks"].pop()
    assert validate_hand_record(short) is not None
    dup = json.loads(json.dumps(rec))
    dup["hands"][1]["handedness"] = dup["hands"][0]["handedness"]
    assert "twice" in validate_hand_record(dup)
    bad_side = json.loads(json.dumps(rec))
    bad_side["hands"][0]["handedness"] = "middle"
    assert validate_hand_record(bad_side) is not None


def test_writer_enforces_order(tmp_path):
    w = HandsWriter(tmp_path)
    res = SyntheticHandEstimator().estimate(IMG, 0)
    w.write(make_hand_record(frame_index=0, t_capture_ns=0, result=res))
    with pytest.raises(SessionFormatError, match="frame_index_contiguous"):
        w.write(make_hand_record(frame_index=2, t_capture_ns=50, result=res))
    with pytest.raises(SessionFormatError, match="t_capture_monotonic"):
        w.write(make_hand_record(frame_index=1, t_capture_ns=0, result=res))
    w.close()


def test_missing_hand_model_is_clear(tmp_path):
    with pytest.raises(ModelLoadError, match="Hand model not found"):
        create_hand_estimator("mediapipe", model_path=str(tmp_path / "none.task"))


def test_garbage_hand_model_fails_to_load(tmp_path):
    bad = tmp_path / "bad.task"
    bad.write_bytes(b"nope")
    with pytest.raises(ModelLoadError, match="failed to load"):
        create_hand_estimator("mediapipe", model_path=str(bad))


def test_cli_records_synced_hands_with_body(video_30, tmp_path, capsys):
    code = main(["--video", str(video_30), "--estimator", "synthetic", "--hands", "--no-display",
                 "--record", str(tmp_path / "rec"), "--summary-json", "-"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["hand_frames"] == 30 and summary["hand_frames_with_hands"] == 30
    s = load_session(summary["sessions"][0])
    assert s.manifest["hands"]["enabled"] is True
    hands = load_hands(s.directory, s.frames)
    assert hands is not None and len(hands) == len(s.frames) == 30
    assert all(h["frame_index"] == f["frame_index"] and h["t_capture_ns"] == f["t_capture_ns"]
               for h, f in zip(hands, s.frames, strict=True))


def test_sessions_without_hands_still_load(video_30, tmp_path, capsys):
    main(["--video", str(video_30), "--estimator", "synthetic", "--no-display", "--record", str(tmp_path / "r"),
          "--summary-json", "-"])
    s = load_session(json.loads(capsys.readouterr().out)["sessions"][0])
    assert load_hands(s.directory, s.frames) is None


def _session_with_hands(tmp_path, video, capsys):
    main(["--video", str(video), "--estimator", "synthetic", "--hands", "--no-display",
          "--record", str(tmp_path / "r"), "--summary-json", "-"])
    s = load_session(json.loads(capsys.readouterr().out)["sessions"][0])
    return s, s.directory / HANDS_FILE


def test_hands_mismatch_and_truncation(video_30, tmp_path, capsys):
    s, path = _session_with_hands(tmp_path, video_30, capsys)
    lines = path.read_text().splitlines()
    rec = json.loads(lines[4])
    rec["t_capture_ns"] += 1
    bad = lines[:4] + [json.dumps(rec)] + lines[5:]
    path.write_text("\n".join(bad) + "\n")
    with pytest.raises(SessionFormatError, match=r"hands.ndjson:5.*hands_match_body"):
        load_hands(s.directory, s.frames)
    # a cut-off tail (partial last line) is tolerated
    path.write_text("\n".join(lines[:10]) + "\n" + lines[10][:20])
    assert len(load_hands(s.directory, s.frames)) == 10
    # extra hand records beyond the body frames are an error
    path.write_text("\n".join(lines + [lines[0]]) + "\n")
    with pytest.raises(SessionFormatError, match="more hand records"):
        load_hands(s.directory, s.frames)


HAND_MODEL = os.environ.get("XDMS_HAND_MODEL") or str(
    Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task")


@pytest.mark.skipif(not os.path.isfile(HAND_MODEL), reason="hand model not available (vision/models/README.md)")
def test_mediapipe_hands_blank_frame_reports_no_hands():
    est = create_hand_estimator("mediapipe", model_path=HAND_MODEL)
    try:
        assert est.estimate(IMG, 0).hands == []
        assert len(est.info.model_sha256) == 64
    finally:
        est.close()
