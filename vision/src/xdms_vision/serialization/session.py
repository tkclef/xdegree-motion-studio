"""Session folders (docs/data-format.md): manifest.json + append-only frames.ndjson.

Writer: validates every record and the ordering rules *as it writes* (fail fast), flushes each line,
and finalises the manifest as ``complete`` (normal stop) or ``interrupted`` (error).
Reader: validates the manifest and every line; a partial final line (crash mid-write) is dropped and
reported, and the session is treated as ``interrupted``. Any other problem raises SessionFormatError
naming the file, line and rule — data is never half-loaded silently.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import APP_NAME, __version__
from ..coords import COORDINATES_MANIFEST
from ..errors import SessionFormatError
from ..landmarks import LANDMARK_SET_ID, NAMES
from .records import validate_frame_record
from .schemas import MANIFEST, first_error

SCHEMA_ID = "xdms.session/1"
MANIFEST_FILE = "manifest.json"
FRAMES_FILE = "frames.ndjson"


def new_session_dir(parent: str | os.PathLike[str], take: str = "take") -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", take)[:40] or "take"
    p = Path(parent) / f"{stamp}_{safe}.xdms"
    n = 1
    while p.exists():
        n += 1
        p = Path(parent) / f"{stamp}_{safe}_{n}.xdms"
    return p


class OrderingChecker:
    """Enforces: frame_index 0,1,2,...; t_capture_ns and source_frame_index strictly increasing."""

    def __init__(self) -> None:
        self.expected_index = 0
        self.last_t = -1
        self.last_src = -1

    def check(self, rec: dict[str, Any]) -> tuple[str, str] | None:
        """Return (message, rule) for the first violation, or None."""
        if rec["frame_index"] != self.expected_index:
            return (f"frame_index {rec['frame_index']} out of sequence (expected {self.expected_index})",
                    "frame_index_contiguous")
        if rec["t_capture_ns"] <= self.last_t:
            return (f"t_capture_ns {rec['t_capture_ns']} not strictly increasing (previous {self.last_t})",
                    "t_capture_monotonic")
        if rec["source_frame_index"] <= self.last_src:
            return (f"source_frame_index {rec['source_frame_index']} not strictly increasing "
                    f"(previous {self.last_src})", "source_index_monotonic")
        self.expected_index += 1
        self.last_t = rec["t_capture_ns"]
        self.last_src = rec["source_frame_index"]
        return None


class SessionWriter:
    def __init__(self, directory: str | os.PathLike[str], *, source: dict[str, Any],
                 estimator: dict[str, Any], session_id: str | None = None) -> None:
        self.dir = Path(directory)
        if self.dir.exists() and any(self.dir.iterdir()):
            raise SessionFormatError("Session directory already exists and is not empty", file=str(self.dir))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest: dict[str, Any] = {
            "schema": SCHEMA_ID,
            "session_id": session_id or uuid.uuid4().hex,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "recording",
            "app": {"name": APP_NAME, "version": __version__},
            "estimator": estimator,
            "source": source,
            "landmark_set": {"id": LANDMARK_SET_ID, "names": list(NAMES)},
            "coordinates": dict(COORDINATES_MANIFEST),
            "calibration": {"type": "none"},
        }
        err = first_error(MANIFEST, self.manifest)
        if err:
            raise SessionFormatError(f"Manifest invalid: {err}", file=MANIFEST_FILE, rule="schema")
        self._write_manifest()
        self._frames = open(self.dir / FRAMES_FILE, "w", encoding="utf-8", newline="\n")
        self._order = OrderingChecker()
        self.frame_count = 0
        self.detected_count = 0
        self._first_t: int | None = None
        self._last_t = 0
        self._closed = False

    def _write_manifest(self) -> None:
        tmp = self.dir / (MANIFEST_FILE + ".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        os.replace(tmp, self.dir / MANIFEST_FILE)  # atomic on Windows and POSIX

    def write(self, rec: dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("Session already closed")
        err = validate_frame_record(rec)
        if err:
            raise SessionFormatError(f"Refusing to write invalid frame: {err}", file=FRAMES_FILE,
                                     line=self.frame_count + 1, rule="schema")
        bad = self._order.check(rec)
        if bad:
            msg, rule = bad
            raise SessionFormatError(msg, file=FRAMES_FILE, line=self.frame_count + 1, rule=rule)
        self._frames.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
        self._frames.flush()
        self.frame_count += 1
        self.detected_count += int(rec["detected"])
        if self._first_t is None:
            self._first_t = rec["t_capture_ns"]
        self._last_t = rec["t_capture_ns"]

    def close(self, *, interrupted: bool = False, frames_dropped: int = 0,
              mean_processing_fps: float | None = None) -> Path:
        if self._closed:
            return self.dir
        self._closed = True
        self._frames.close()
        stats: dict[str, Any] = {
            "frame_count": self.frame_count,
            "detected_count": self.detected_count,
            "frames_dropped": int(frames_dropped),
            "duration_ns": (self._last_t - self._first_t) if self._first_t is not None else 0,
        }
        if mean_processing_fps is not None:
            stats["mean_processing_fps"] = round(float(mean_processing_fps), 3)
        self.manifest["stats"] = stats
        self.manifest["status"] = "interrupted" if interrupted else "complete"
        self._write_manifest()
        return self.dir

    def __enter__(self) -> SessionWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close(interrupted=exc_type is not None)


@dataclass
class SessionData:
    directory: Path
    manifest: dict[str, Any]
    frames: list[dict[str, Any]]
    status: str
    warnings: list[str] = field(default_factory=list)

    @property
    def interrupted(self) -> bool:
        return self.status != "complete"


class SessionReader:
    """Validating loader. Use ``load_session(path)`` for the common case."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.dir = Path(directory)

    def load(self) -> SessionData:
        mpath = self.dir / MANIFEST_FILE
        fpath = self.dir / FRAMES_FILE
        if not self.dir.is_dir():
            raise SessionFormatError("Session folder not found", file=str(self.dir))
        if not mpath.is_file():
            raise SessionFormatError("manifest.json missing", file=str(mpath), rule="layout")
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise SessionFormatError(f"manifest.json is not valid JSON ({e})", file=str(mpath),
                                     rule="json") from e
        if isinstance(manifest, dict) and manifest.get("schema") != SCHEMA_ID:
            raise SessionFormatError(
                f"Unsupported session schema '{manifest.get('schema')}' (this build reads {SCHEMA_ID})",
                file=str(mpath), rule="schema_version")
        err = first_error(MANIFEST, manifest)
        if err:
            raise SessionFormatError(f"manifest invalid: {err}", file=str(mpath), rule="schema")
        if not fpath.is_file():
            raise SessionFormatError("frames.ndjson missing", file=str(fpath), rule="layout")

        warnings: list[str] = []
        status = manifest["status"]
        raw = fpath.read_bytes()
        lines = raw.split(b"\n")
        partial_tail = lines[-1] != b""  # file does not end with newline => last line may be partial
        if not partial_tail:
            lines = lines[:-1]
        frames: list[dict[str, Any]] = []
        order = OrderingChecker()
        for n, line in enumerate(lines, start=1):
            is_last = n == len(lines)
            try:
                rec = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                if is_last and partial_tail:
                    warnings.append(f"{fpath.name}:{n}: incomplete final line dropped (recording was cut off)")
                    status = "interrupted"
                    break
                raise SessionFormatError(f"not valid JSON ({e.__class__.__name__})", file=str(fpath), line=n,
                                         rule="json") from e
            problem = validate_frame_record(rec)
            if problem:
                raise SessionFormatError(problem, file=str(fpath), line=n, rule="schema")
            bad = order.check(rec)
            if bad:
                msg, rule = bad
                raise SessionFormatError(msg, file=str(fpath), line=n, rule=rule)
            frames.append(rec)

        if status == "recording":
            warnings.append("Session was never finalised (status 'recording'); treating as interrupted")
            status = "interrupted"
        if manifest["status"] == "complete" and status == "complete":
            expected = manifest["stats"]["frame_count"]
            if expected != len(frames):
                raise SessionFormatError(
                    f"manifest stats.frame_count={expected} but frames.ndjson has {len(frames)} frames",
                    file=str(fpath), rule="frame_count_matches")
        return SessionData(self.dir, manifest, frames, status, warnings)


def load_session(directory: str | os.PathLike[str]) -> SessionData:
    return SessionReader(directory).load()
