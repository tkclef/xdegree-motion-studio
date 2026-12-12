"""Thread-safe bounded outgoing queue with the documented backpressure policy.

Kinds: "control" (status, errors, replies: small, never dropped, may exceed the bound),
"pose" (pose_result) and "preview" (preview_frame).

When the bound is reached:
  * a new preview is dropped (counted);
  * a new pose_result first evicts the oldest queued preview (counted);
  * otherwise, LIVE sources drop the oldest queued pose_result (counted, `ipc_frames_dropped`);
    FILE sources block the producer until the client catches up (zero loss), unless cancelled.
The `seq` of dropped messages is simply missing, so receivers can see gaps.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from .protocol import encode, make_message


class Outbox:
    def __init__(self, wake: Callable[[], None], maxsize: int = 64) -> None:
        self._cond = threading.Condition()
        self._items: list[tuple[bytes, str]] = []
        self._seq = 0
        self._closed = False
        self._wake = wake
        self.maxsize = maxsize
        self.max_depth = 0
        self.dropped_pose = 0
        self.dropped_preview = 0

    # -- producer side ----------------------------------------------------------------------------
    def push(self, type_: str, payload: dict[str, Any], *, re: int | None = None, kind: str = "control",
             block: bool = False, cancel: Callable[[], bool] | None = None) -> bool:
        """Queue a message. Returns False if it was dropped or the outbox is closed."""
        with self._cond:
            if self._closed:
                return False
            if kind != "control":
                while len(self._items) >= self.maxsize:
                    if kind == "preview":
                        self.dropped_preview += 1
                        return False
                    idx = self._find("preview")
                    if idx is not None:
                        del self._items[idx]
                        self.dropped_preview += 1
                        continue
                    if block:
                        self._cond.wait(0.1)
                        if self._closed or (cancel is not None and cancel()):
                            return False
                        continue
                    idx = self._find("pose")
                    if idx is None:
                        return False
                    del self._items[idx]
                    self.dropped_pose += 1
            line = encode(make_message(type_, payload, seq=self._seq, re=re))
            self._seq += 1
            self._items.append((line, kind))
            self.max_depth = max(self.max_depth, len(self._items))
        self._wake()
        return True

    def _find(self, kind: str) -> int | None:
        for i, (_, k) in enumerate(self._items):
            if k == kind:
                return i
        return None

    # -- consumer side ----------------------------------------------------------------------------
    def pop(self) -> bytes | None:
        with self._cond:
            if not self._items:
                return None
            line, _ = self._items.pop(0)
            self._cond.notify_all()
            return line

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._wake()
