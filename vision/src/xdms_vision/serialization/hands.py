"""hands.ndjson: one record per BODY frame, linked by frame_index and t_capture_ns.

Writing one line per frame (empty ``hands`` list when none were seen) makes synchronisation explicit and
lets the loader detect missing or extra frames. Hand data is optional: sessions without hands.ndjson load
exactly as before.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from ..errors import SessionFormatError
from ..pose.hands import HandResult
from .schemas import HAND, first_error

HANDS_FILE = "hands.ndjson"
ROUND = 6


def make_hand_record(*, frame_index: int, t_capture_ns: int, result: HandResult) -> dict[str, Any]:
    return {
        "frame_index": int(frame_index),
        "t_capture_ns": int(t_capture_ns),
        "hands": [
            {"handedness": h.handedness, "score": round(h.score, ROUND),
             "image_landmarks": [[round(float(v), ROUND) for v in p] for p in h.image_landmarks],
             "world_landmarks": [[round(float(v), ROUND) for v in p] for p in h.world_landmarks]}
            for h in result.hands
        ],
    }


def validate_hand_record(rec: Any) -> str | None:
    err = first_error(HAND, rec)
    if err:
        return err
    sides = [h["handedness"] for h in rec["hands"]]
    if len(sides) != len(set(sides)):
        return "hands: the same handedness appears twice in one frame"
    for i, h in enumerate(rec["hands"]):
        for key in ("image_landmarks", "world_landmarks"):
            if not all(math.isfinite(v) for p in h[key] for v in p):
                return f"hands/{i}/{key}: non-finite value"
    return None


class HandsWriter:
    """Writes hands.ndjson inside an existing session folder. Call write() once per body frame, in order."""

    def __init__(self, session_dir: str | os.PathLike[str]) -> None:
        self._f = open(Path(session_dir) / HANDS_FILE, "w", encoding="utf-8", newline="\n")
        self._expected = 0
        self._last_t = -1
        self.frames_with_hands = 0

    def write(self, rec: dict[str, Any]) -> None:
        err = validate_hand_record(rec)
        if err:
            raise SessionFormatError(f"Refusing to write invalid hand record: {err}", file=HANDS_FILE,
                                     line=self._expected + 1, rule="schema")
        if rec["frame_index"] != self._expected:
            raise SessionFormatError(f"frame_index {rec['frame_index']} out of sequence (expected {self._expected})",
                                     file=HANDS_FILE, line=self._expected + 1, rule="frame_index_contiguous")
        if rec["t_capture_ns"] <= self._last_t:
            raise SessionFormatError("t_capture_ns not strictly increasing", file=HANDS_FILE,
                                     line=self._expected + 1, rule="t_capture_monotonic")
        self._f.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
        self._f.flush()
        self._expected += 1
        self._last_t = rec["t_capture_ns"]
        self.frames_with_hands += int(bool(rec["hands"]))

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


def load_hands(session_dir: str | os.PathLike[str], body_frames: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Load and validate hands.ndjson against the already-loaded body frames. None if the file is absent.

    A cut-off recording may have fewer hand lines than body frames (tail missing): that is allowed and the
    missing tail is simply absent. A hand line that disagrees with its body frame is an error.
    """
    path = Path(session_dir) / HANDS_FILE
    if not path.is_file():
        return None
    raw = path.read_bytes().split(b"\n")
    partial_tail = raw[-1] != b""
    lines = raw if partial_tail else raw[:-1]
    out: list[dict[str, Any]] = []
    for n, line in enumerate(lines, start=1):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            if n == len(lines) and partial_tail:
                break  # incomplete final line from an interrupted recording
            raise SessionFormatError("not valid JSON", file=str(path), line=n, rule="json") from e
        problem = validate_hand_record(rec)
        if problem:
            raise SessionFormatError(problem, file=str(path), line=n, rule="schema")
        if n > len(body_frames):
            raise SessionFormatError(f"more hand records than body frames ({len(body_frames)})", file=str(path),
                                     line=n, rule="hands_match_body")
        body = body_frames[n - 1]
        if rec["frame_index"] != body["frame_index"] or rec["t_capture_ns"] != body["t_capture_ns"]:
            raise SessionFormatError(
                f"does not match body frame {body['frame_index']} (t_capture_ns {rec['t_capture_ns']} vs "
                f"{body['t_capture_ns']})", file=str(path), line=n, rule="hands_match_body")
        out.append(rec)
    return out
