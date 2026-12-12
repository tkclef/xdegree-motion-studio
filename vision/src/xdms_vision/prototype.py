"""Phase 1 standalone prototype: camera/video -> pose -> overlay window (+ optional session recording).

Examples:
    python -m xdms_vision.prototype --video clip.mp4
    python -m xdms_vision.prototype --camera 0 --record sessions/
    python -m xdms_vision.prototype --list-cameras
    python -m xdms_vision.prototype --video clip.mp4 --no-display --record out/ --summary-json -

Keys in the window: q / Esc quit, r start/stop recording, m toggle mirror (display only), f toggle fullscreen.

Exit codes: 0 ok, 1 internal error, 2 usage, 3 source unavailable, 4 model load failed, 5 decode error,
6 session format error, 130 interrupted by Ctrl-C (session still finalised).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .capture.pipeline import CapturePipeline
from .capture.sources import FrameSource, open_source, probe_cameras
from .draw import Hud, draw_hands, draw_hud, draw_pose
from .errors import XdmsError
from .pose import create_estimator
from .pose.base import PoseEstimator
from .pose.hands import HandEstimator, HandResult, create_hand_estimator
from .serialization.hands import HandsWriter, make_hand_record
from .serialization.records import make_frame_record
from .serialization.session import SessionWriter, new_session_dir
from .tracking.quality import FpsMeter, QualityTracker

WINDOW = "xDegree Motion Studio - vision prototype"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xdms-prototype", description="xDegree Motion Studio vision prototype")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int, metavar="INDEX", help="webcam index (see --list-cameras)")
    src.add_argument("--video", metavar="PATH", help="video file to process")
    src.add_argument("--list-cameras", action="store_true", help="probe camera indices and exit")
    p.add_argument("--backend", default="any", choices=["any", "msmf", "dshow", "v4l2", "avfoundation"],
                   help="camera backend (Windows: try msmf, then dshow)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument("--estimator", default="mediapipe", choices=["mediapipe", "synthetic"],
                   help="'synthetic' is a TEST-ONLY generator that ignores the image")
    p.add_argument("--model", metavar="PATH", help="path to pose_landmarker_*.task")
    p.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    p.add_argument("--hands", action="store_true",
                   help="also track hands/fingers (21 points per hand; needs hand_landmarker.task, slower)")
    p.add_argument("--hand-model", metavar="PATH", help="path to hand_landmarker.task")
    p.add_argument("--record", metavar="DIR", help="record a session into a new folder under DIR")
    p.add_argument("--record-on-start", action="store_true",
                   help="with a display, start recording immediately (otherwise press r)")
    p.add_argument("--take", default="take", help="name used in the session folder")
    p.add_argument("--no-display", action="store_true", help="headless: no window (recording starts at once)")
    p.add_argument("--display-width", type=int, default=1280, metavar="PX",
                   help="preview window width in pixels (default 1280; display only, recordings are unaffected)")
    p.add_argument("--flip", action="store_true",
                   help="un-mirror the camera: flip frames left-right BEFORE tracking and recording (use when "
                        "your camera/driver delivers a mirrored picture; keeps left/right hand labels correct)")
    p.add_argument("--mirror", action="store_true", help="mirror the preview (display only; data stays unmirrored)")
    p.add_argument("--max-frames", type=int, help="stop after N processed frames")
    p.add_argument("--conf-threshold", type=float, default=0.5, help="visibility below this is 'low confidence'")
    p.add_argument("--summary-json", metavar="PATH", help="write a run summary as JSON ('-' for stdout)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


class Runner:
    def __init__(self, args: argparse.Namespace, source: FrameSource, estimator: PoseEstimator,
                 hand_estimator: HandEstimator | None = None) -> None:
        self.args = args
        self.source = source
        self.estimator = estimator
        self.hand_estimator = hand_estimator
        self.hands_writer: HandsWriter | None = None
        self.last_hands = HandResult([])
        self.hand_frames = 0
        self.hand_frames_with_hands = 0
        self.pipeline = CapturePipeline(source)
        self.quality = QualityTracker(threshold=args.conf_threshold)
        self.fps_in = FpsMeter()
        self.writer: SessionWriter | None = None
        self.sessions: list[str] = []
        self.mirror = bool(args.mirror)
        self.stop_requested = False
        self.frame_index = 0
        self.display = not args.no_display
        self._t_start = time.monotonic()
        self._rec_frame_index = 0

    # --- recording -------------------------------------------------------------------------------
    def start_recording(self) -> None:
        if self.writer or not self.args.record:
            return
        d = new_session_dir(self.args.record, self.args.take)
        self.writer = SessionWriter(d, source=self.source.info.to_manifest(),
                                    estimator=self.estimator.info.to_manifest())
        self._rec_frame_index = 0
        if self.hand_estimator is not None:
            self.hands_writer = HandsWriter(d)
            self.writer.manifest["hands"] = {"enabled": True, "estimator": self.hand_estimator.info.to_manifest(),
                                             "file": "hands.ndjson", "handedness": "performer_own_side"}
            self.writer._write_manifest()
        self._rec_dropped_at_start = self.pipeline.stats.frames_dropped
        print(f"[rec] recording to {d}", file=sys.stderr)

    def stop_recording(self, *, interrupted: bool = False) -> None:
        if not self.writer:
            return
        dropped = self.pipeline.stats.frames_dropped - self._rec_dropped_at_start
        if self.hands_writer:
            self.hands_writer.close()
            self.hands_writer = None
        d = self.writer.close(interrupted=interrupted, frames_dropped=dropped,
                              mean_processing_fps=self._mean_fps())
        self.sessions.append(str(d))
        print(f"[rec] {'INTERRUPTED' if interrupted else 'saved'}: {d} ({self.writer.frame_count} frames)",
              file=sys.stderr)
        self.writer = None

    def _mean_fps(self) -> float:
        dt = time.monotonic() - self._t_start
        return self.quality.frames / dt if dt > 0 else 0.0

    # --- main loop --------------------------------------------------------------------------------
    def run(self) -> None:
        import cv2

        if self.args.record and (not self.display or self.args.record_on_start):
            self.start_recording()
        self.pipeline.start()
        self.fullscreen = False
        if self.display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            w, h = self.source.info.width, self.source.info.height
            if w > 0 and h > 0:
                dw = max(320, self.args.display_width)
                cv2.resizeWindow(WINDOW, dw, round(dw * h / w))
        while not self.stop_requested:
            frame = self.pipeline.get()
            if frame is None:
                break
            self.fps_in.tick()
            result = self.estimator.estimate(frame.image_bgr, frame.t_capture_ns)
            t_done = time.monotonic_ns()
            self.quality.update(result)
            if self.hand_estimator is not None:
                self.last_hands = self.hand_estimator.estimate(frame.image_bgr, frame.t_capture_ns)
                self.hand_frames += 1
                self.hand_frames_with_hands += int(bool(self.last_hands.hands))
            if self.writer:
                rec = make_frame_record(frame_index=self._rec_frame_index,
                                        source_frame_index=frame.source_frame_index,
                                        t_capture_ns=frame.t_capture_ns, result=result, t_processed_ns=t_done)
                self.writer.write(rec)
                if self.hands_writer:
                    self.hands_writer.write(make_hand_record(frame_index=self._rec_frame_index,
                                                             t_capture_ns=frame.t_capture_ns, result=self.last_hands))
                self._rec_frame_index += 1
            self.frame_index += 1
            if self.display:
                img = frame.image_bgr.copy()
                if self.mirror:
                    img = cv2.flip(img, 1)
                dw = max(320, self.args.display_width)
                if img.shape[1] < dw:  # upscale first so the skeleton and text are drawn crisp at display size
                    img = cv2.resize(img, (dw, round(dw * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_LINEAR)
                draw_pose(img, result, mirror=self.mirror)
                if self.hand_estimator is not None:
                    draw_hands(img, self.last_hands, mirror=self.mirror)
                draw_hud(img, self._hud())
                cv2.imshow(WINDOW, img)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("r") and self.args.record:
                    self.stop_recording() if self.writer else self.start_recording()
                if key == ord("m"):
                    self.mirror = not self.mirror
                if key == ord("f"):
                    self.fullscreen = not self.fullscreen
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if self.args.max_frames and self.frame_index >= self.args.max_frames:
                break

    def _hud(self) -> Hud:
        return Hud(fps_in=self.fps_in.fps, fps_processed=self.quality.processed_fps.fps,
                   frames_dropped=self.pipeline.stats.frames_dropped, queue_depth=self.pipeline.queue_depth(),
                   detected=self.quality.last_detected, low_conf=self.quality.last_low_conf,
                   recording=self.writer is not None, estimator_name=self.estimator.info.name,
                   synthetic=self.estimator.info.name.startswith("synthetic"),
                   hands_enabled=self.hand_estimator is not None,
                   hands_seen=[h.handedness for h in self.last_hands.hands])

    def shutdown(self, *, interrupted: bool) -> None:
        self.stop_recording(interrupted=interrupted)
        self.pipeline.stop()
        self.estimator.close()
        if self.hand_estimator is not None:
            self.hand_estimator.close()
        if self.display:
            import cv2
            cv2.destroyAllWindows()

    def summary(self) -> dict[str, Any]:
        return {
            "frames_processed": self.quality.frames,
            "frames_detected": self.quality.detected,
            "detection_rate": round(self.quality.detection_rate, 4),
            "frames_read": self.pipeline.stats.frames_read,
            "frames_dropped": self.pipeline.stats.frames_dropped,
            "max_queue_depth": self.pipeline.stats.max_queue_depth,
            "mean_processing_fps": round(self._mean_fps(), 2),
            "source": self.source.info.to_manifest(),
            "estimator": self.estimator.info.to_manifest(),
            "hand_frames": self.hand_frames,
            "hand_frames_with_hands": self.hand_frames_with_hands,
            "sessions": self.sessions,
        }


def _print_error(e: XdmsError) -> None:
    print(f"ERROR [{e.code}]: {e.message}", file=sys.stderr)
    if e.detail:
        print(f"  detail: {e.detail}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_cameras:
        cams = probe_cameras(backend=args.backend)
        print(json.dumps(cams, indent=2) if cams else "No cameras found.")
        return 0 if cams else 3
    if args.record:
        Path(args.record).mkdir(parents=True, exist_ok=True)

    source = estimator = hand_estimator = runner = None
    interrupted = False
    exit_code = 0
    prev_sigint = signal.getsignal(signal.SIGINT)
    try:
        estimator = create_estimator(args.estimator, model_path=args.model, variant=args.variant)
        if args.hands:
            hand_estimator = create_hand_estimator("synthetic" if args.estimator == "synthetic" else "mediapipe",
                                                   model_path=args.hand_model)
        source = open_source(camera=args.camera, video=args.video, backend=args.backend,
                             width=args.width, height=args.height, fps=args.fps, flip=args.flip)
        runner = Runner(args, source, estimator, hand_estimator)

        def _on_sigint(signum: int, frame: object) -> None:
            nonlocal interrupted
            interrupted = True
            runner.stop_requested = True  # type: ignore[union-attr]

        signal.signal(signal.SIGINT, _on_sigint)
        runner.run()
    except XdmsError as e:
        _print_error(e)
        exit_code = e.exit_code
    except KeyboardInterrupt:
        interrupted = True
    except Exception as e:  # last resort: still shut down cleanly and say what happened
        print(f"ERROR [INTERNAL]: {e.__class__.__name__}: {e}", file=sys.stderr)
        exit_code = 1
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if runner is not None:
            runner.shutdown(interrupted=interrupted or exit_code != 0)
        else:
            if source is not None:
                source.close()
            if estimator is not None:
                estimator.close()
            if hand_estimator is not None:
                hand_estimator.close()
    if interrupted and exit_code == 0:
        exit_code = 130
    if runner is not None and args.summary_json:
        text = json.dumps(runner.summary(), indent=2)
        if args.summary_json == "-":
            print(text)
        else:
            Path(args.summary_json).write_text(text, encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
