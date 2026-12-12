"""End-to-end demo / manual smoke test for the vision service.

Starts the service as a child process, connects like the desktop app will, captures N frames, prints a
summary, then shuts the service down and checks that it exited cleanly.

    python -m xdms_vision.service.demo --video clip.mp4 --frames 120
    python -m xdms_vision.service.demo --camera 0 --frames 200 --hands
    python -m xdms_vision.service.demo --video clip.mp4 --estimator synthetic     # no model needed (test data)

Exit codes: 0 all good, 1 a check failed, 3 source problem, 4 model problem, 5 service did not start.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from .client import ClientError, VisionClient

_EXIT = {"SOURCE_UNAVAILABLE": 3, "DECODE_ERROR": 3, "MODEL_LOAD_FAILED": 4}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m xdms_vision.service.demo")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--video")
    ap.add_argument("--backend", default="any")
    ap.add_argument("--flip", action="store_true", help="un-mirror the camera (flip frames before tracking)")
    ap.add_argument("--estimator", default="mediapipe", choices=["mediapipe", "synthetic"])
    ap.add_argument("--model")
    ap.add_argument("--hands", action="store_true")
    ap.add_argument("--hand-model")
    ap.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    ap.add_argument("--frames", type=int, default=100, help="stop after this many pose results")
    ap.add_argument("--preview", action="store_true", help="also receive throttled JPEG preview frames")
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args(argv)

    cmd = [sys.executable, "-m", "xdms_vision.service", "--port", "0", "--estimator", args.estimator]
    if args.model:
        cmd += ["--model", args.model]
    if args.hands:
        cmd += ["--hands"]
        if args.hand_model:
            cmd += ["--hand-model", args.hand_model]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, text=True)
    code = 1
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        try:
            ready = json.loads(line)
            assert ready["xdms_service"] == "ready"
        except Exception:
            print(f"ERROR: service did not announce itself (got: {line!r})", file=sys.stderr)
            return 5
        print(f"service ready on port {ready['port']} (protocol v{ready['protocol']})")
        with VisionClient("127.0.0.1", ready["port"], ready["token"], timeout=args.timeout) as c:
            print("hello_ack:", json.dumps(c.hello_ack["payload"]))  # type: ignore[index]
            spec = ({"kind": "camera", "index": args.camera, "backend": args.backend} if args.camera is not None
                    else {"kind": "video", "path": args.video})
            if args.flip:
                spec["flip_horizontal"] = True
            c.send("select_source", spec)
            info = c.expect({"source_info"})["payload"]
            print(f"source: {info['kind']} {info['width']}x{info['height']} @ {info['nominal_fps']:.1f} fps")
            payload = {"model_variant": args.variant, "hands": args.hands,
                       "preview": {"enabled": args.preview, "max_fps": 10, "max_width": 640}}
            c.send("start_capture", payload)
            n = previews = with_hands = detected = 0
            last_t = -1
            ordered = True
            t0 = time.monotonic()
            last_status: dict = {}
            while n < args.frames:
                msg = c.recv(args.timeout)
                if msg is None:
                    print("ERROR: timed out waiting for frames", file=sys.stderr)
                    return 1
                t = msg["type"]
                if t == "pose_result":
                    p = msg["payload"]
                    ordered &= p["t_capture_ns"] > last_t and p["frame_index"] == n
                    last_t = p["t_capture_ns"]
                    n += 1
                    detected += int(p["detected"])
                    with_hands += int(bool(p.get("hands")))
                elif t == "preview_frame":
                    previews += 1
                elif t == "status":
                    last_status = msg["payload"]
                    if last_status["state"] == "eos":
                        break
                elif t == "error":
                    e = msg["payload"]
                    print(f"ERROR [{e['code']}]: {e['message']}", file=sys.stderr)
                    return _EXIT.get(e["code"], 1)
            dt = time.monotonic() - t0
            c.send("stop_capture")
            c.expect({"status"}, raise_on_error=False)
            c.send("shutdown")
            c.expect({"shutdown_ack"})
        print(f"pose results: {n} in {dt:.1f}s ({n / dt:.1f}/s) | person detected in {detected} | "
              f"frames with hands {with_hands} | previews {previews}")
        print(f"timestamps strictly increasing and frame_index contiguous: {ordered}")
        if last_status:
            print(f"last status: dropped {last_status.get('frames_dropped')}, ipc-dropped "
                  f"{last_status.get('ipc_frames_dropped')}, fps_processed {last_status.get('fps_processed')}")
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            print("ERROR: the service did not exit within 5 s of shutdown", file=sys.stderr)
            return 1
        print(f"service exit code: {rc}")
        code = 0 if (ordered and rc == 0) else 1
    except ClientError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        code = _EXIT.get(e.code or "", 1)
    finally:
        if proc.poll() is None:
            proc.kill()
    return code


if __name__ == "__main__":
    sys.exit(main())
