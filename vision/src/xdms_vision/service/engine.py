"""CaptureEngine: capture + inference on its own thread, streaming results into an Outbox."""

from __future__ import annotations

import base64
import contextlib
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2

from ..capture.pipeline import CapturePipeline
from ..capture.sources import FrameSource
from ..errors import XdmsError
from ..pose.base import PoseEstimator
from ..pose.hands import HandEstimator, HandResult
from ..serialization.hands import make_hand_record
from ..serialization.records import make_frame_record
from ..tracking.quality import FpsMeter, QualityTracker
from .outbox import Outbox
from .protocol import error_payload


@dataclass(frozen=True)
class PreviewConfig:
    enabled: bool = False
    max_fps: float = 15.0
    max_width: int = 640


class CaptureEngine(threading.Thread):
    def __init__(self, *, source: FrameSource, pose: PoseEstimator, hands: HandEstimator | None, outbox: Outbox,
                 preview: PreviewConfig = PreviewConfig(), status_interval: float = 0.5,  # noqa: B008
                 on_finished: Callable[[], None] | None = None) -> None:
        super().__init__(name="xdms-engine", daemon=True)
        self.source, self.pose, self.hands, self.outbox = source, pose, hands, outbox
        self.preview = preview
        self.status_interval = status_interval
        self.on_finished = on_finished
        self.live = source.info.live
        self.stop_event = threading.Event()
        self.finished = threading.Event()
        self.frames_processed = 0
        self.ended_by_eos = False
        self._pipeline: CapturePipeline | None = None

    def stop(self, timeout: float = 5.0) -> None:
        self.stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    # -- helpers ----------------------------------------------------------------------------------
    def _status(self, state: str, quality: QualityTracker, fps_in: FpsMeter, **extra: Any) -> None:
        pipe = self._pipeline
        payload: dict[str, Any] = {
            "state": state,
            "fps_in": round(fps_in.fps, 2),
            "fps_processed": round(quality.processed_fps.fps, 2),
            "frames_dropped": pipe.stats.frames_dropped if pipe else 0,
            "ipc_frames_dropped": self.outbox.dropped_pose,
            "frames_processed": self.frames_processed,
            "queue_depth": pipe.queue_depth() if pipe else 0,
            "detected": quality.last_detected,
            "low_confidence_joints": list(quality.last_low_conf),
        }
        payload.update(extra)
        self.outbox.push("status", payload)

    def _preview(self, image: Any, frame_index: int) -> None:
        h, w = image.shape[:2]
        mw = self.preview.max_width
        if w > mw:
            image = cv2.resize(image, (mw, max(1, round(h * mw / w))), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            self.outbox.push("preview_frame", {
                "frame_index": frame_index, "width": w, "height": h,
                "jpeg_base64": base64.b64encode(buf.tobytes()).decode("ascii")}, kind="preview")

    # -- thread body ------------------------------------------------------------------------------
    def run(self) -> None:
        quality = QualityTracker()
        fps_in = FpsMeter()
        pipeline = CapturePipeline(self.source)
        self._pipeline = pipeline
        last_status = last_preview = 0.0
        final_state = "idle"
        try:
            pipeline.start()
            self._status("capturing", quality, fps_in, estimator=self.pose.info.to_manifest(),
                         hand_estimator=self.hands.info.to_manifest() if self.hands else None)
            while not self.stop_event.is_set():
                got_frame = True
                try:
                    frame = pipeline.get(timeout=0.25)
                except queue.Empty:
                    frame, got_frame = None, False  # nothing yet (e.g. camera stalled): only housekeeping
                if got_frame and frame is None:
                    self.ended_by_eos = True
                    final_state = "eos"
                    break
                now = time.monotonic()
                if frame is not None:
                    fps_in.tick()
                    res = self.pose.estimate(frame.image_bgr, frame.t_capture_ns)
                    hres: HandResult | None = None
                    if self.hands is not None:
                        hres = self.hands.estimate(frame.image_bgr, frame.t_capture_ns)
                    t_done = time.monotonic_ns()
                    quality.update(res)
                    rec = make_frame_record(frame_index=self.frames_processed,
                                            source_frame_index=frame.source_frame_index,
                                            t_capture_ns=frame.t_capture_ns, result=res, t_processed_ns=t_done)
                    if hres is not None:
                        rec["hands"] = make_hand_record(frame_index=0, t_capture_ns=0, result=hres)["hands"]
                    self.outbox.push("pose_result", rec, kind="pose", block=not self.live,
                                     cancel=self.stop_event.is_set)
                    if self.preview.enabled and now - last_preview >= 1.0 / self.preview.max_fps:
                        last_preview = now
                        self._preview(frame.image_bgr, self.frames_processed)
                    self.frames_processed += 1
                if now - last_status >= self.status_interval:
                    last_status = now
                    self._status("capturing", quality, fps_in)
        except XdmsError as e:
            self.outbox.push("error", error_payload(e.code, e.message, recoverable=e.recoverable, detail=e.detail))
        except Exception as e:  # never let the thread die silently
            self.outbox.push("error", error_payload("INTERNAL", f"{e.__class__.__name__}: {e}", recoverable=False))
        finally:
            with contextlib.suppress(Exception):
                pipeline.stop()  # also releases the camera / file
            for est in (self.pose, self.hands):
                if est is not None:
                    with contextlib.suppress(Exception):
                        est.close()
            self._status(final_state, quality, fps_in)
            self.finished.set()
            if self.on_finished:
                self.on_finished()
