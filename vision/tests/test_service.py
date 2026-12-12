"""Integration tests for the vision service: in-process server on a thread + the Python client.

More cases are listed in docs/HANDOFF (section 5); this file holds the core ones and the regression test for
the heartbeat-starvation bug found on Windows (a slow camera open used to get the client disconnected).
"""

import asyncio
import threading
import time

import pytest

from xdms_vision.capture.sources import Frame, SourceInfo
from xdms_vision.errors import SourceUnavailableError
from xdms_vision.pose import create_estimator
from xdms_vision.pose.hands import create_hand_estimator
from xdms_vision.serialization.schemas import IPC, first_error
from xdms_vision.service.client import ClientError, VisionClient
from xdms_vision.service.server import ServiceServer, default_source_factory


class ServiceThread:
    """Runs a ServiceServer on its own event loop thread."""

    def __init__(self, **kw):
        kw.setdefault("pose_factory", lambda variant: create_estimator("synthetic"))
        kw.setdefault("hand_factory", lambda: create_hand_estimator("synthetic"))
        kw.setdefault("exit_on_disconnect", False)
        self.kw = kw
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.server: ServiceServer | None = None

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.server = ServiceServer(**self.kw)
        self.port, self.token = self.loop.run_until_complete(self.server.start())
        self.ready.set()
        self.loop.run_until_complete(self.server.wait_closed())
        self.loop.run_until_complete(asyncio.sleep(0.05))
        self.loop.close()

    def __enter__(self):
        self.thread.start()
        assert self.ready.wait(5), "service did not start"
        return self

    def client(self, **kw) -> VisionClient:
        return VisionClient("127.0.0.1", self.port, self.token, timeout=kw.pop("timeout", 10.0), **kw)

    def __exit__(self, *exc):
        if self.server is not None and self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.server.request_exit, "test over")
            self.thread.join(5)


def assert_valid(msg):
    assert first_error(IPC, msg) is None, (first_error(IPC, msg), msg["type"])


def test_handshake_and_ping():
    with ServiceThread() as svc, svc.client() as c:
        assert_valid(c.hello_ack)
        assert c.hello_ack["payload"]["protocol"] == 1 and "hands" in c.hello_ack["payload"]["capabilities"]
        seq = c.send("ping")
        pong = c.expect({"pong"})
        assert pong["re"] == seq


def test_wrong_token_is_rejected_and_service_survives():
    with ServiceThread() as svc:
        bad = VisionClient("127.0.0.1", svc.port, "wrong", timeout=5)
        bad.connect(handshake=False)
        bad.send("hello", {"token": "wrong", "client_version": "t"})
        with pytest.raises(ClientError, match="AUTH"):
            bad.expect({"hello_ack"})
        bad.close()
        with svc.client() as good:  # the service is still up for a correct client
            assert good.hello_ack is not None


def test_full_video_capture_is_ordered_and_schema_valid(video_30):
    with ServiceThread() as svc, svc.client() as c:
        c.send("select_source", {"kind": "video", "path": str(video_30)})
        info = c.expect({"source_info"})
        assert_valid(info)
        assert info["payload"]["frame_count"] == 30 and len(info["payload"]["path_sha256"]) == 64
        c.send("start_capture", {"hands": True})
        results, last_state = [], None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            m = c.recv(5)
            assert m is not None
            assert_valid(m)
            if m["type"] == "pose_result":
                results.append(m["payload"])
            elif m["type"] == "status":
                last_state = m["payload"]["state"]
                if last_state == "eos":
                    break
        assert [r["frame_index"] for r in results] == list(range(30))
        ts = [r["t_capture_ns"] for r in results]
        assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
        assert all(len(r["hands"]) == 2 for r in results) and last_state == "eos"


def test_missing_video_is_a_recoverable_error_and_connection_stays_usable(tmp_path):
    with ServiceThread() as svc, svc.client() as c:
        c.send("select_source", {"kind": "video", "path": str(tmp_path / "nope.mp4")})
        with pytest.raises(ClientError) as ei:
            c.expect({"source_info"})
        assert ei.value.code == "SOURCE_UNAVAILABLE" and ei.value.msg["payload"]["recoverable"] is True
        c.send("ping")
        c.expect({"pong"})


class SlowOpenCamera:
    """A fake live source that takes a long time to open, like a Windows webcam via MSMF."""

    def __init__(self, open_seconds: float):
        time.sleep(open_seconds)
        self.info = SourceInfo(kind="camera", index=0, backend="any", width=8, height=8, nominal_fps=30.0,
                               live=True)
        self.closed = threading.Event()
        self.n = 0

    def read(self):
        if self.n >= 5:
            return None
        self.n += 1
        import numpy as np
        return Frame(np.zeros((8, 8, 3), np.uint8), self.n - 1, self.n * 1000)

    def close(self):
        self.closed.set()


def test_slow_source_open_does_not_starve_the_heartbeat():
    """Regression: on Windows a webcam can take >5 s to open. The server used to stop reading (and so
    stopped seeing the client's pongs) while the command ran, then closed the client as 'silent'."""
    opened = []

    def factory(spec):
        src = SlowOpenCamera(1.2)
        opened.append(src)
        return src

    with ServiceThread(source_factory=factory, heartbeat_interval=0.1, heartbeat_timeout=0.5) as svc, \
            svc.client(timeout=10) as c:
        c.send("select_source", {"kind": "camera", "index": 0})
        info = c.expect({"source_info"}, timeout=10)  # takes ~1.2 s, i.e. longer than heartbeat_timeout
        assert info["payload"]["live"] is True
        c.send("ping")
        c.expect({"pong"})  # still connected


def test_silent_client_is_dropped_after_heartbeat_timeout():
    with ServiceThread(heartbeat_interval=0.05, heartbeat_timeout=0.3) as svc:
        c = svc.client(auto_pong=False)  # never answers pings
        c.connect()
        with pytest.raises(ClientError, match="closed|lost"):
            c.expect({"never"}, timeout=3)
        c.close()


def test_default_source_factory_rejects_missing_camera():
    with pytest.raises(SourceUnavailableError):
        default_source_factory({"kind": "camera", "index": 97})


def test_second_client_gets_busy_but_a_quick_reconnect_is_allowed():
    with ServiceThread(busy_grace=0.2) as svc:
        first = svc.client()
        first.connect()
        second = svc.client()
        second.connect(handshake=False)
        with pytest.raises(ClientError, match="BUSY"):
            second.expect({"hello_ack"})
        second.close()
        first.close()
        again = svc.client()  # reconnect right after closing must work, not report BUSY
        again.connect()
        assert again.hello_ack is not None
        again.close()
