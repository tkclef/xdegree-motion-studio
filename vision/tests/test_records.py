import json
import math

import numpy as np

from xdms_vision.pose.base import PoseResult
from xdms_vision.pose.synthetic import SyntheticPoseEstimator
from xdms_vision.serialization.records import make_frame_record, record_to_result, validate_frame_record
from xdms_vision.serialization.schemas import IPC, first_error


def _detected():
    return SyntheticPoseEstimator().estimate(np.zeros((240, 320, 3), np.uint8), 0)


def test_detected_record_valid_and_roundtrips_json():
    rec = make_frame_record(frame_index=0, source_frame_index=5, t_capture_ns=123, result=_detected(),
                            t_processed_ns=456)
    assert validate_frame_record(rec) is None
    back = json.loads(json.dumps(rec))
    assert back == rec
    res = record_to_result(back)
    assert res.detected and len(res.world_landmarks) == 33 and len(res.image_landmarks[0]) == 5


def test_not_detected_is_null_never_invented():
    rec = make_frame_record(frame_index=0, source_frame_index=0, t_capture_ns=0, result=PoseResult.none())
    assert rec["image_landmarks"] is None and rec["world_landmarks"] is None
    assert validate_frame_record(rec) is None


def test_invalid_records_rejected():
    good = make_frame_record(frame_index=0, source_frame_index=0, t_capture_ns=0, result=_detected())
    short = dict(good, image_landmarks=good["image_landmarks"][:32])
    assert validate_frame_record(short) is not None
    contradictory = dict(good, detected=False)
    assert validate_frame_record(contradictory) is not None
    bad_vis = json.loads(json.dumps(good))
    bad_vis["world_landmarks"][3][3] = 1.7
    assert validate_frame_record(bad_vis) is not None
    nan = json.loads(json.dumps(good))
    nan["world_landmarks"][0][0] = math.nan
    assert "non-finite" in (validate_frame_record(nan) or "")


def test_record_is_valid_ipc_pose_result_payload():
    rec = make_frame_record(frame_index=0, source_frame_index=0, t_capture_ns=0, result=_detected())
    msg = {"v": 1, "type": "pose_result", "seq": 1, "re": None, "t_send_ns": 1, "payload": rec}
    assert first_error(IPC, msg) is None
