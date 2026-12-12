import json

import cv2
import numpy as np
from test_service import ServiceThread

from xdms_vision.capture.sources import FlipSource, Frame, SourceInfo, VideoFileSource, open_source
from xdms_vision.prototype import main
from xdms_vision.serialization.schemas import IPC, first_error
from xdms_vision.serialization.session import load_session


class OneFrame:
    def __init__(self):
        self.info = SourceInfo(kind="camera", index=0, backend="any", width=4, height=1, nominal_fps=30.0, live=True)
        self.sent = False
        self.closed = False

    def read(self):
        if self.sent:
            return None
        self.sent = True
        return Frame(np.array([[[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]], np.uint8), 7, 123)

    def close(self):
        self.closed = True


def test_flip_source_mirrors_image_and_keeps_metadata():
    inner = OneFrame()
    src = FlipSource(inner)
    f = src.read()
    assert f.image_bgr[0, :, 0].tolist() == [4, 3, 2, 1]
    assert (f.source_frame_index, f.t_capture_ns) == (7, 123)
    assert src.read() is None
    assert src.info.to_manifest()["flipped_horizontal"] is True
    src.close()
    assert inner.closed


def test_unflipped_manifest_has_no_flag(video_30):
    assert "flipped_horizontal" not in VideoFileSource(str(video_30)).info.to_manifest()


def test_open_source_flip_flag(video_30):
    src = open_source(video=str(video_30), flip=True)
    plain = VideoFileSource(str(video_30))
    a, b = src.read().image_bgr, plain.read().image_bgr
    assert np.array_equal(a, cv2.flip(b, 1))
    src.close()
    plain.close()


def test_cli_flip_is_recorded_in_manifest(video_30, tmp_path, capsys):
    assert main(["--video", str(video_30), "--estimator", "synthetic", "--no-display", "--flip",
                 "--record", str(tmp_path / "r"), "--summary-json", "-"]) == 0
    s = load_session(json.loads(capsys.readouterr().out)["sessions"][0])
    assert s.manifest["source"]["flipped_horizontal"] is True
    assert s.manifest["coordinates"]["image_mirrored"] is False  # the stored data is un-mirrored


def test_service_select_source_flip_flag(video_30):
    msg = {"v": 1, "type": "select_source", "seq": 1, "re": None, "t_send_ns": 1,
           "payload": {"kind": "video", "path": "x.mp4", "flip_horizontal": True}}
    assert first_error(IPC, msg) is None
    with ServiceThread() as svc, svc.client() as c:  # type: VisionClient
        c.send("select_source", {"kind": "video", "path": str(video_30), "flip_horizontal": True})
        info = c.expect({"source_info"})
        assert info["payload"]["flipped_horizontal"] is True
