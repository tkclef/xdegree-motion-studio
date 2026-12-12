"""Run the vision service:  python -m xdms_vision.service --port 0 --estimator mediapipe

On startup the service prints exactly one JSON line to stdout:
    {"xdms_service":"ready","port":53127,"token":"<hex>","protocol":1}
Everything else (logs) goes to stderr. Exit codes: 0 normal, 1 internal error, 2 usage, 4 model load failed
(only with --check-models).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .. import __version__
from ..pose import create_estimator
from ..pose.hands import create_hand_estimator
from .protocol import PROTOCOL_VERSION
from .server import ServiceServer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m xdms_vision.service",
                                description="xDegree Motion Studio vision service")
    p.add_argument("--port", type=int, default=0, help="TCP port on 127.0.0.1 (0 = pick a free one)")
    p.add_argument("--estimator", default="mediapipe", choices=["mediapipe", "synthetic"],
                   help="'synthetic' is a TEST-ONLY generator that ignores the image")
    p.add_argument("--model", metavar="PATH", help="pose_landmarker_*.task (default: vision/models/)")
    p.add_argument("--hands", action="store_true", help="allow clients to request hand tracking")
    p.add_argument("--hand-model", metavar="PATH", help="hand_landmarker.task")
    p.add_argument("--token", help="use this token instead of a random one (testing only)")
    p.add_argument("--connect-timeout", type=float, default=30.0,
                   help="exit if no client connects within N seconds (0 = wait forever)")
    p.add_argument("--no-exit-on-disconnect", action="store_true",
                   help="keep running after the client disconnects (default: exit, so no orphan holds the camera)")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


async def _amain(args: argparse.Namespace) -> int:
    def pose_factory(variant: str):  # type: ignore[no-untyped-def]
        return create_estimator(args.estimator, model_path=args.model, variant=variant)

    hand_factory = None
    if args.hands:
        def hand_factory():  # type: ignore[no-untyped-def]
            return create_hand_estimator("synthetic" if args.estimator == "synthetic" else "mediapipe",
                                         model_path=args.hand_model)

    server = ServiceServer(pose_factory=pose_factory, hand_factory=hand_factory, token=args.token,
                           connect_timeout=args.connect_timeout, exit_on_disconnect=not args.no_exit_on_disconnect)
    port, token = await server.start(port=args.port)
    print(json.dumps({"xdms_service": "ready", "port": port, "token": token, "protocol": PROTOCOL_VERSION}),
          flush=True)
    await server.wait_closed()
    logging.getLogger("xdms.service").info("stopped (%s)", server.exit_reason)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return asyncio.run(_amain(args))
    except KeyboardInterrupt:
        return 0
    except OSError as e:
        print(f"ERROR: could not start the service: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
