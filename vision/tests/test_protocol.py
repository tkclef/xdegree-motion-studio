import json
import threading
import time

import pytest

from xdms_vision.serialization.schemas import IPC, first_error
from xdms_vision.service.outbox import Outbox
from xdms_vision.service.protocol import (
    ERROR_CODES,
    MAX_LINE_BYTES,
    ProtocolError,
    encode,
    error_payload,
    make_message,
    parse_line,
)


def line(**over):
    msg = {"v": 1, "type": "ping", "seq": 1, "re": None, "t_send_ns": 5, "payload": {}}
    msg.update(over)
    return json.dumps(msg).encode()


def test_make_encode_parse_roundtrip_and_schema():
    msg = make_message("hello", {"token": "t", "client_version": "0"}, seq=3, t_send_ns=9)
    raw = encode(msg)
    assert raw.endswith(b"\n") and raw.count(b"\n") == 1
    assert parse_line(raw.rstrip(b"\n")) == msg
    assert first_error(IPC, msg) is None


@pytest.mark.parametrize("raw,code,fatal", [
    (b"{not json", "BAD_REQUEST", False),
    (b"[1,2]", "BAD_REQUEST", False),
    (b"\xff\xfe", "BAD_REQUEST", False),
    (line(v=2), "PROTOCOL_MISMATCH", True),
    (json.dumps({"type": "ping"}).encode(), "PROTOCOL_MISMATCH", True),  # no 'v' at all
    (line(type="teleport"), "BAD_REQUEST", False),
    (line(seq=-1), "BAD_REQUEST", False),
    (line(payload=[]), "BAD_REQUEST", False),
    (b"x" * (MAX_LINE_BYTES + 1), "BAD_REQUEST", True),
])
def test_parse_rejects(raw, code, fatal):
    with pytest.raises(ProtocolError) as ei:
        parse_line(raw)
    assert ei.value.code == code and ei.value.fatal is fatal and ei.value.message


@pytest.mark.parametrize("type_,payload", [
    ("hello", {}),                                          # token required
    ("select_source", {"kind": "camera"}),                  # index required
    ("select_source", {"kind": "video", "path": ""}),       # empty path
    ("select_source", {"kind": "camera", "index": -1}),
    ("start_capture", {"model_variant": "huge"}),
    ("start_capture", {"preview": {"max_fps": 0}}),
    ("start_capture", {"preview": {"max_width": 4}}),
    ("status", {"state": "weird", "fps_in": 0, "fps_processed": 0, "frames_dropped": 0}),
    ("error", {"code": "NOPE", "message": "m", "recoverable": True}),
    ("hello_ack", {"service_version": "1"}),
])
def test_schema_rejects_bad_payloads(type_, payload):
    with pytest.raises(ProtocolError):
        parse_line(line(type=type_, payload=payload))


@pytest.mark.parametrize("type_,payload", [
    ("select_source", {"kind": "camera", "index": 0, "backend": "dshow", "width": 640}),
    ("select_source", {"kind": "video", "path": "C:\\clips\\a.mp4"}),
    ("start_capture", {}),
    ("start_capture", {"model_variant": "lite", "hands": True,
                       "preview": {"enabled": True, "max_fps": 15, "max_width": 640}}),
    ("stop_capture", {}), ("list_sources", {}), ("shutdown", {}),
])
def test_schema_accepts_good_payloads(type_, payload):
    assert parse_line(line(type=type_, payload=payload))["type"] == type_


def test_error_payload_codes():
    for code in ERROR_CODES:
        assert error_payload(code, "m", recoverable=True)["code"] == code
    with pytest.raises(AssertionError):
        error_payload("NOT_A_CODE", "m", recoverable=True)


# ---- Outbox: the documented backpressure policy ------------------------------------------------------------
def make_box(n=3):
    wakes = []
    return Outbox(lambda: wakes.append(1), maxsize=n), wakes


def drain(box):
    out = []
    while (ln := box.pop()) is not None:
        out.append(json.loads(ln))
    return out


def test_outbox_seq_is_monotonic_and_wakes_consumer():
    box, wakes = make_box(10)
    for _ in range(4):
        box.push("status", {"state": "idle"})
    assert [m["seq"] for m in drain(box)] == [0, 1, 2, 3] and len(wakes) == 4


def test_outbox_control_messages_are_never_dropped_even_over_bound():
    box, _ = make_box(2)
    for _ in range(6):
        assert box.push("status", {"state": "idle"})
    assert len(box) == 6


def test_outbox_full_drops_new_preview_but_keeps_pose():
    box, _ = make_box(2)
    box.push("pose_result", {"i": 0}, kind="pose")
    box.push("pose_result", {"i": 1}, kind="pose")
    assert box.push("preview_frame", {}, kind="preview") is False
    assert box.dropped_preview == 1 and box.dropped_pose == 0 and len(box) == 2


def test_outbox_pose_evicts_queued_preview_first():
    box, _ = make_box(2)
    box.push("preview_frame", {"p": 1}, kind="preview")
    box.push("pose_result", {"i": 0}, kind="pose")
    assert box.push("pose_result", {"i": 1}, kind="pose") is True
    kinds = [m["type"] for m in drain(box)]
    assert kinds == ["pose_result", "pose_result"] and box.dropped_preview == 1 and box.dropped_pose == 0


def test_outbox_live_mode_drops_oldest_pose_and_counts():
    box, _ = make_box(2)
    for i in range(5):
        box.push("pose_result", {"i": i}, kind="pose", block=False)
    assert [m["payload"]["i"] for m in drain(box)] == [3, 4]
    assert box.dropped_pose == 3 and box.max_depth <= 2


def test_outbox_file_mode_blocks_until_space_and_loses_nothing():
    box, _ = make_box(2)
    box.push("pose_result", {"i": 0}, kind="pose")
    box.push("pose_result", {"i": 1}, kind="pose")
    done = threading.Event()

    def producer():
        box.push("pose_result", {"i": 2}, kind="pose", block=True)
        done.set()

    threading.Thread(target=producer, daemon=True).start()
    assert not done.wait(0.3)  # blocked: queue is full
    box.pop()
    assert done.wait(2.0)
    assert [m["payload"]["i"] for m in drain(box)] == [1, 2] and box.dropped_pose == 0


def test_outbox_blocked_producer_is_cancellable_and_close_releases_it():
    box, _ = make_box(1)
    box.push("pose_result", {}, kind="pose")
    flag = threading.Event()
    res = []
    t = threading.Thread(target=lambda: res.append(box.push("pose_result", {}, kind="pose", block=True,
                                                            cancel=flag.is_set)), daemon=True)
    t.start()
    time.sleep(0.2)
    flag.set()
    t.join(2)
    assert res == [False] and not t.is_alive()
    box.close()
    assert box.push("status", {}) is False
