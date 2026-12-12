"""Blocking Python client for the vision service: the test harness, and a reference for the C++ client.

Auto-answers ``ping`` with ``pong`` (never returned to the caller). Every other message is returned in
arrival order; ``expect`` buffers non-matching messages in ``backlog`` so nothing is lost.
"""

from __future__ import annotations

import json
import socket
import time
from collections import deque
from typing import Any

from .. import __version__
from .protocol import PROTOCOL_VERSION, encode, make_message


class ClientError(Exception):
    """The service answered with an `error` message (or the connection ended unexpectedly)."""

    def __init__(self, message: str, *, code: str | None = None, msg: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.msg = msg


class VisionClient:
    def __init__(self, host: str, port: int, token: str, *, timeout: float = 10.0, auto_pong: bool = True) -> None:
        self.host, self.port, self.token, self.timeout = host, port, token, timeout
        self.auto_pong = auto_pong
        self._sock: socket.socket | None = None
        self._buf = b""
        self._seq = 0
        self.backlog: deque[dict[str, Any]] = deque()
        self.hello_ack: dict[str, Any] | None = None

    # -- connection -------------------------------------------------------------------------------
    def connect(self, *, handshake: bool = True) -> dict[str, Any] | None:
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        if handshake:
            self.send("hello", {"token": self.token, "client_version": __version__})
            self.hello_ack = self.expect({"hello_ack"})
            return self.hello_ack
        return None

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> VisionClient:
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- sending / receiving ----------------------------------------------------------------------
    def send(self, type_: str, payload: dict[str, Any] | None = None, *, re: int | None = None) -> int:
        assert self._sock is not None, "not connected"
        seq = self._seq
        self._seq += 1
        self._sock.sendall(encode(make_message(type_, payload, seq=seq, re=re)))
        return seq

    def send_raw(self, data: bytes) -> None:
        assert self._sock is not None
        self._sock.sendall(data)

    def _read(self, timeout: float) -> dict[str, Any] | None:
        """Next non-ping message from the socket (ignores the backlog). None on timeout."""
        assert self._sock is not None, "not connected"
        deadline = time.monotonic() + timeout
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line, self._buf = self._buf[:nl], self._buf[nl + 1:]
                msg = json.loads(line.decode("utf-8"))
                if msg["type"] == "ping":
                    if self.auto_pong:
                        self.send("pong", re=msg["seq"])
                    continue
                return msg  # type: ignore[no-any-return]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sock.settimeout(remaining)
            try:
                chunk = self._sock.recv(1 << 20)
            except TimeoutError:
                return None
            except (ConnectionError, OSError) as e:
                raise ClientError(f"connection lost: {e}") from e
            if not chunk:
                raise ClientError("connection closed by the service")
            self._buf += chunk

    def recv(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Next message (backlog first), or None on timeout. Raises ClientError if the connection closed."""
        if self.backlog:
            return self.backlog.popleft()
        return self._read(self.timeout if timeout is None else timeout)

    @staticmethod
    def _as_error(msg: dict[str, Any]) -> ClientError:
        p = msg["payload"]
        return ClientError(f"{p['code']}: {p['message']}", code=p["code"], msg=msg)

    def expect(self, types: set[str], *, timeout: float | None = None, raise_on_error: bool = True) -> dict[str, Any]:
        """Wait for a message whose type is in ``types``. Other messages stay in ``backlog`` in order.

        An `error` message raises ClientError unless 'error' is in ``types`` or ``raise_on_error`` is False.
        """
        raising = raise_on_error and "error" not in types
        for i, m in enumerate(self.backlog):
            if m["type"] in types:
                del self.backlog[i]
                return m
            if raising and m["type"] == "error":
                del self.backlog[i]
                raise self._as_error(m)
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while True:
            msg = self._read(max(0.0, deadline - time.monotonic()))
            if msg is None:
                raise ClientError(f"timed out waiting for {sorted(types)}")
            if msg["type"] in types:
                return msg
            if raising and msg["type"] == "error":
                raise self._as_error(msg)
            self.backlog.append(msg)

    def collect(self, *, until: set[str] | None = None, max_messages: int = 10_000,
                timeout: float | None = None) -> list[dict[str, Any]]:
        """Read messages until one of type in ``until`` arrives (included) or the timeout/limit hits."""
        out: list[dict[str, Any]] = []
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while len(out) < max_messages:
            msg = self.recv(max(0.0, deadline - time.monotonic()))
            if msg is None:
                break
            out.append(msg)
            if until and msg["type"] in until:
                break
        return out


__all__ = ["PROTOCOL_VERSION", "ClientError", "VisionClient"]
