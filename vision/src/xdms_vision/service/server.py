"""Vision service server (asyncio). One client at a time, token-authenticated, localhost only.

Lifecycle (see docs/ipc-protocol.md):
  start() -> listening, returns (port, token)  ->  client hello  ->  commands  ->  shutdown / disconnect.
The service exits after an authenticated client disconnects (``exit_on_disconnect``) so a crashed desktop
app never leaves an orphan process holding the camera.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import secrets
import time
from collections.abc import Callable
from typing import Any

from .. import __version__
from ..capture.sources import FlipSource, FrameSource, open_source, probe_cameras
from ..errors import XdmsError
from ..pose.base import PoseEstimator
from ..pose.hands import HandEstimator
from .engine import CaptureEngine, PreviewConfig
from .outbox import Outbox
from .protocol import (
    CLIENT_TYPES,
    MAX_LINE_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    encode,
    error_payload,
    make_message,
    parse_line,
)

log = logging.getLogger("xdms.service")

PoseFactory = Callable[[str], PoseEstimator]  # model_variant -> estimator (may raise ModelLoadError)
HandFactory = Callable[[], HandEstimator]
SourceFactory = Callable[[dict[str, Any]], FrameSource]


def default_source_factory(spec: dict[str, Any]) -> FrameSource:
    if spec["kind"] == "camera":
        return open_source(camera=spec["index"], backend=spec.get("backend", "any"), width=spec.get("width"),
                           height=spec.get("height"), fps=spec.get("fps"))
    return open_source(video=spec["path"])


class ServiceServer:
    def __init__(self, *, pose_factory: PoseFactory, hand_factory: HandFactory | None = None,
                 source_factory: SourceFactory = default_source_factory, token: str | None = None,
                 heartbeat_interval: float = 1.0, heartbeat_timeout: float = 5.0, hello_timeout: float = 10.0,
                 connect_timeout: float = 0.0, exit_on_disconnect: bool = True, status_interval: float = 0.5,
                 outbox_size: int = 64, busy_grace: float = 0.5,
                 capabilities: tuple[str, ...] = ("camera", "video", "preview")) -> None:
        self.pose_factory = pose_factory
        self.hand_factory = hand_factory
        self.source_factory = source_factory
        self.token = token or secrets.token_hex(16)
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_timeout = heartbeat_timeout
        self.hello_timeout = hello_timeout
        self.connect_timeout = connect_timeout
        self.exit_on_disconnect = exit_on_disconnect
        self.status_interval = status_interval
        self.outbox_size = outbox_size
        self.busy_grace = busy_grace  # a reconnecting client may arrive before the old session finished cleaning up
        self.capabilities = capabilities + (("hands",) if hand_factory else ())
        self.port = 0
        self._server: asyncio.base_events.Server | None = None
        self._done: asyncio.Event | None = None
        self._busy = False
        self._connect_timer: asyncio.TimerHandle | None = None
        self.exit_reason = ""

    # -- lifecycle --------------------------------------------------------------------------------
    async def start(self, host: str = "127.0.0.1", port: int = 0) -> tuple[int, str]:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("The vision service only listens on localhost")
        self._done = asyncio.Event()
        self._server = await asyncio.start_server(self._on_connect, host, port, limit=MAX_LINE_BYTES)
        self.port = self._server.sockets[0].getsockname()[1]
        if self.connect_timeout > 0:
            loop = asyncio.get_running_loop()
            self._connect_timer = loop.call_later(self.connect_timeout, self._no_client_yet)
        return self.port, self.token

    def _no_client_yet(self) -> None:
        if not self._busy:
            self.request_exit(f"no client connected within {self.connect_timeout:g}s")

    def request_exit(self, reason: str) -> None:
        if self._done is not None and not self._done.is_set():
            self.exit_reason = reason
            log.info("exiting: %s", reason)
            self._done.set()

    async def wait_closed(self) -> None:
        assert self._done is not None
        await self._done.wait()
        await self.close()

    async def close(self) -> None:
        if self._connect_timer:
            self._connect_timer.cancel()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 2.0)
            self._server = None

    # -- connections ------------------------------------------------------------------------------
    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._busy:
            end = time.monotonic() + self.busy_grace
            while self._busy and time.monotonic() < end:
                await asyncio.sleep(0.02)
        if self._busy:
            with contextlib.suppress(Exception):
                writer.write(encode(make_message(
                    "error", error_payload("BUSY", "Another client is already connected", recoverable=False),
                    seq=0)))
                await writer.drain()
            writer.close()
            return
        self._busy = True
        session = _Session(self, reader, writer)
        try:
            await session.run()
        except Exception:
            log.exception("session crashed")
        finally:
            await session.cleanup()
            self._busy = False
            if session.authed and self.exit_on_disconnect:
                self.request_exit("client disconnected")


class _Session:
    def __init__(self, server: ServiceServer, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.srv = server
        self.reader, self.writer = reader, writer
        self.loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self.outbox = Outbox(self._wake_writer, maxsize=server.outbox_size)
        self.authed = False
        self.closing = False
        self.last_rx = time.monotonic()
        self.spec: dict[str, Any] | None = None
        self.source: FrameSource | None = None
        self.engine: CaptureEngine | None = None
        self.state = "idle"
        self._tasks: list[asyncio.Task[None]] = []
        self._cmds: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    # -- sending ----------------------------------------------------------------------------------
    def _wake_writer(self) -> None:
        """Called from any thread when the outbox has something to send."""
        with contextlib.suppress(RuntimeError):  # event loop already closed during shutdown
            self.loop.call_soon_threadsafe(self._wake.set)

    def _notify_engine_finished(self) -> None:
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self._engine_finished)

    def send(self, type_: str, payload: dict[str, Any] | None = None, *, re: int | None = None) -> None:
        self.outbox.push(type_, payload or {}, re=re)

    def send_error(self, code: str, message: str, *, recoverable: bool = True, re: int | None = None,
                   detail: str | None = None) -> None:
        self.send("error", error_payload(code, message, recoverable=recoverable, detail=detail), re=re)

    def status(self, state: str, *, re: int | None = None, **extra: Any) -> None:
        self.state = state
        p: dict[str, Any] = {"state": state, "fps_in": 0.0, "fps_processed": 0.0, "frames_dropped": 0}
        p.update(extra)
        self.send("status", p, re=re)

    async def flush(self, timeout: float = 2.0) -> None:
        end = time.monotonic() + timeout
        while len(self.outbox) and time.monotonic() < end and not self.writer.is_closing():
            await asyncio.sleep(0.01)

    async def _writer_task(self) -> None:
        try:
            while True:
                line = self.outbox.pop()
                if line is None:
                    if self.outbox.closed:
                        return
                    await self._wake.wait()
                    self._wake.clear()
                    continue
                self.writer.write(line)
                await self.writer.drain()
        except (ConnectionError, OSError):
            self.closing = True

    async def _heartbeat_task(self) -> None:
        while not self.closing:
            await asyncio.sleep(self.srv.heartbeat_interval)
            if not self.authed:
                continue
            if time.monotonic() - self.last_rx > self.srv.heartbeat_timeout:
                log.warning("no data from client for %.1fs: closing", self.srv.heartbeat_timeout)
                self.closing = True
                self.writer.close()
                return
            self.send("ping")

    # -- main loop --------------------------------------------------------------------------------
    # The reader never runs a slow command itself: it answers ping/pong at once (so the heartbeat stays
    # truthful while e.g. a webcam takes many seconds to open) and queues everything else for a worker.
    async def run(self) -> None:
        self._tasks = [asyncio.create_task(self._writer_task()), asyncio.create_task(self._heartbeat_task()),
                       asyncio.create_task(self._command_worker())]
        first = True
        while not self.closing:
            try:
                timeout = self.srv.hello_timeout if first else None
                line = await asyncio.wait_for(self.reader.readline(), timeout)
            except asyncio.TimeoutError:
                self.send_error("AUTH", "No hello received in time", recoverable=False)
                break
            except (asyncio.LimitOverrunError, ValueError):
                self.send_error("BAD_REQUEST", f"Message longer than {MAX_LINE_BYTES} bytes", recoverable=False)
                break
            except (ConnectionError, OSError):
                break
            if not line:
                break  # EOF: client went away
            self.last_rx = time.monotonic()
            try:
                msg = parse_line(line.rstrip(b"\r\n"))
                if msg["type"] not in CLIENT_TYPES:
                    raise ProtocolError("BAD_REQUEST", f"'{msg['type']}' is not a client message")
                if first and msg["type"] != "hello":
                    raise ProtocolError("AUTH", "The first message must be 'hello' with the token", fatal=True)
            except ProtocolError as e:
                self.send_error(e.code, e.message, recoverable=not e.fatal)
                if e.fatal:
                    break
                continue
            first = False
            t = msg["type"]
            if t == "ping":
                self.send("pong", re=msg["seq"])
            elif t == "pong":
                pass
            elif t == "hello":
                if not await self._handle(msg):
                    break
            else:
                self._cmds.put_nowait(msg)
        if not self.closing:
            await self.flush()

    async def _handle(self, msg: dict[str, Any]) -> bool:
        """Run one command, turning errors into protocol errors. False => close the connection."""
        try:
            return await self.dispatch(msg)
        except XdmsError as e:
            self.send_error(e.code, e.message, recoverable=e.recoverable, re=msg["seq"], detail=e.detail)
            return e.code != "AUTH"
        except Exception as e:
            log.exception("handler failed")
            self.send_error("INTERNAL", f"{e.__class__.__name__}: {e}", recoverable=True, re=msg["seq"])
            return True

    async def _command_worker(self) -> None:
        while True:
            msg = await self._cmds.get()
            if not await self._handle(msg):
                await self.flush()
                self.closing = True
                self.writer.close()  # unblocks the reader, which then ends the session
                return

    async def cleanup(self) -> None:
        self.closing = True
        await self.stop_engine()
        self._close_source()
        self.outbox.close()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        with contextlib.suppress(Exception):
            self.writer.close()
            await asyncio.wait_for(self.writer.wait_closed(), 1.0)

    # -- command handlers -------------------------------------------------------------------------
    def _open_source_blocking(self, spec: dict[str, Any]) -> FrameSource:
        """Open the source (runs in a worker thread); wraps it to un-mirror frames when requested."""
        src = self.srv.source_factory(spec)
        return FlipSource(src) if spec.get("flip_horizontal") else src

    async def dispatch(self, msg: dict[str, Any]) -> bool:
        """Handle one validated message. Return False to close the connection."""
        t, seq, p = msg["type"], msg["seq"], msg["payload"]
        if t == "hello":
            if not hmac.compare_digest(str(p["token"]).encode(), self.srv.token.encode()):
                self.send_error("AUTH", "Wrong token", recoverable=False, re=seq)
                return False
            self.authed = True
            if self.srv._connect_timer:
                self.srv._connect_timer.cancel()
            self.send("hello_ack", {"service_version": __version__, "protocol": PROTOCOL_VERSION,
                                    "capabilities": list(self.srv.capabilities)}, re=seq)
        elif t == "list_sources":
            cams = await self.loop.run_in_executor(None, probe_cameras)
            self.send("sources", {"cameras": cams}, re=seq)
        elif t == "select_source":
            await self.select_source(p, seq)
        elif t == "start_capture":
            await self.start_capture(p, seq)
        elif t == "stop_capture":
            await self.stop_engine()
            self.status("idle", re=seq)
        elif t == "shutdown":
            await self.stop_engine()
            self.send("shutdown_ack", re=seq)
            await self.flush()
            self.srv.request_exit("shutdown requested")
            return False
        return True

    def _close_source(self) -> None:
        if self.source is not None:
            with contextlib.suppress(Exception):
                self.source.close()
            self.source = None

    async def select_source(self, spec: dict[str, Any], seq: int) -> None:
        if self.engine is not None:
            self.send_error("BAD_REQUEST", "Stop the current capture before selecting another source", re=seq)
            return
        self._close_source()
        self.spec = None
        self.status("opening")
        try:
            source = await self.loop.run_in_executor(None, self._open_source_blocking, spec)
        except XdmsError:
            self.status("idle")
            raise
        self.source, self.spec = source, spec
        info = source.info
        payload: dict[str, Any] = {"kind": info.kind, "width": info.width, "height": info.height,
                                   "nominal_fps": info.nominal_fps, "live": info.live}
        if info.frame_count is not None:
            payload["frame_count"] = info.frame_count
            if info.nominal_fps > 0:
                payload["duration_ms"] = round(info.frame_count * 1000.0 / info.nominal_fps)
        if info.sha256:
            payload["path_sha256"] = info.sha256
        if info.index is not None:
            payload["index"] = info.index
        if info.extra.get("flipped_horizontal"):
            payload["flipped_horizontal"] = True
        self.status("idle")
        self.send("source_info", payload, re=seq)

    async def start_capture(self, p: dict[str, Any], seq: int) -> None:
        if self.engine is not None:
            self.send_error("BAD_REQUEST", "Capture is already running", re=seq)
            return
        if self.spec is None:
            self.send_error("BAD_REQUEST", "Select a source first (select_source)", re=seq)
            return
        want_hands = bool(p.get("hands"))
        if want_hands and self.srv.hand_factory is None:
            self.send_error("BAD_REQUEST", "This service was started without hand tracking", re=seq)
            return
        self.status("opening", re=seq)
        pose: PoseEstimator | None = None
        hands: HandEstimator | None = None
        try:
            if self.source is None:  # a previous capture consumed (closed) the source: reopen it
                self.source = await self.loop.run_in_executor(None, self._open_source_blocking, self.spec)
            pose = await self.loop.run_in_executor(None, self.srv.pose_factory, p.get("model_variant", "full"))
            if want_hands and self.srv.hand_factory is not None:
                hands = await self.loop.run_in_executor(None, self.srv.hand_factory)
        except XdmsError:
            for est in (pose, hands):
                if est is not None:
                    est.close()
            self.status("idle")
            raise
        pv = p.get("preview") or {}
        cfg = PreviewConfig(enabled=bool(pv.get("enabled", False)), max_fps=float(pv.get("max_fps", 15)),
                            max_width=int(pv.get("max_width", 640)))
        source, self.source = self.source, None  # the engine now owns the source
        self.engine = CaptureEngine(source=source, pose=pose, hands=hands, outbox=self.outbox, preview=cfg,
                                    status_interval=self.srv.status_interval,
                                    on_finished=self._notify_engine_finished)
        self.state = "capturing"
        self.engine.start()

    def _engine_finished(self) -> None:
        self.engine = None
        self.state = "idle"

    async def stop_engine(self) -> None:
        eng = self.engine
        if eng is None:
            return
        self.state = "stopping"
        await self.loop.run_in_executor(None, eng.stop)
        self.engine = None
        self.state = "idle"
