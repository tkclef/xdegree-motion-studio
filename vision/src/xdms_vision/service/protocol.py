"""xdms.ipc v1: message envelope, encoding and validation. No I/O here (see server.py / client.py)."""

from __future__ import annotations

import json
import time
from typing import Any

from ..serialization.schemas import IPC, first_error

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 4 * 1024 * 1024

ERROR_CODES = ("AUTH", "PROTOCOL_MISMATCH", "BUSY", "BAD_REQUEST", "SOURCE_UNAVAILABLE", "DECODE_ERROR",
               "MODEL_LOAD_FAILED", "BACKPRESSURE", "INTERNAL")

# Messages a client may send. Everything else in the schema enum is server-to-client only.
CLIENT_TYPES = frozenset({"hello", "list_sources", "select_source", "start_capture", "stop_capture", "ping",
                          "pong", "shutdown"})


class ProtocolError(Exception):
    """A malformed or unacceptable message. ``code`` is one of ERROR_CODES."""

    def __init__(self, code: str, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fatal = fatal  # fatal => the connection is closed after the error is sent


def make_message(type_: str, payload: dict[str, Any] | None = None, *, seq: int, re: int | None = None,
                 t_send_ns: int | None = None) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "type": type_, "seq": seq, "re": re,
            "t_send_ns": time.monotonic_ns() if t_send_ns is None else t_send_ns,
            "payload": payload if payload is not None else {}}


def encode(msg: dict[str, Any]) -> bytes:
    return json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def error_payload(code: str, message: str, *, recoverable: bool, detail: str | None = None) -> dict[str, Any]:
    assert code in ERROR_CODES, code
    p: dict[str, Any] = {"code": code, "message": message, "recoverable": recoverable}
    if detail:
        p["detail"] = detail
    return p


def parse_line(line: bytes) -> dict[str, Any]:
    """Decode and validate one incoming line. Raises ProtocolError with a user-readable message."""
    if len(line) > MAX_LINE_BYTES:
        raise ProtocolError("BAD_REQUEST", f"Message longer than {MAX_LINE_BYTES} bytes", fatal=True)
    try:
        msg = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError("BAD_REQUEST", f"Message is not valid JSON ({e.__class__.__name__})") from e
    if not isinstance(msg, dict):
        raise ProtocolError("BAD_REQUEST", "Message must be a JSON object")
    v = msg.get("v")
    if v != PROTOCOL_VERSION:
        raise ProtocolError("PROTOCOL_MISMATCH",
                            f"Unsupported protocol version {v!r}; this service speaks v{PROTOCOL_VERSION}",
                            fatal=True)
    err = first_error(IPC, msg)
    if err:
        raise ProtocolError("BAD_REQUEST", f"Invalid message: {err}")
    return msg
