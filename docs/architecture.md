# Architecture — ADR-001: Process split, IPC and data model

Status: **Proposed** (Phase 0) · Decision owner: you

## Context

The product needs responsive desktop UI, replaceable pose models, and data that stays trustworthy (timestamps, confidence, honest 3D). The spec recommends a C++/Qt 6 shell plus a Python vision process, with Windows first.

## Decision

Two local processes, one owner per resource:

```
┌──────────────────────────── Desktop (C++ / Qt 6 Widgets) ───────────────────────────┐
│ app/        main window, settings, service lifecycle (QProcess + Job Object)         │
│ ui/         source picker, status bar (FPS, drops, low-confidence joints), errors    │
│ ipc/        VisionClient: QTcpSocket, NDJSON framing, schema version check, heartbeat│
│ capture/    session controller: start/stop recording, writes session folder          │
│ timeline/   playback clock driven by recorded t_capture_ns (not wall clock)          │
│ viewport/   QOpenGLWidget stick skeleton, axis gizmo, "ESTIMATED 3D" label           │
│ export/     (Phase 5+) BVH writer calling the motion module                          │
└──────────────▲───────────────────────────────────────────────────────────────────────┘
               │ localhost TCP 127.0.0.1:<ephemeral>, newline-delimited JSON, protocol v1
               │ (port + one-time token announced on service stdout at startup)
┌──────────────┴──────────────── Vision service (Python 3.12) ────────────────────────┐
│ service/        asyncio TCP server, message dispatch, graceful shutdown             │
│ capture/        FrameSource interface → CameraSource, VideoFileSource (OpenCV)      │
│ pose/           PoseEstimator interface → MediaPipePoseEstimator (Tasks API)        │
│ tracking/       quality metrics: FPS, drop counter, low-confidence joint list       │
│ filtering/      (Phase 5) smoothing, short-gap fill, all flagged, timing preserved  │
│ serialization/  frame records ↔ JSON, schema validation                             │
│ coords.py       THE single coordinate-convention module (see below)                 │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

**Who owns what**
- The **vision service owns the camera/video and inference.** The desktop never opens the camera, so device locking stays in one place.
- The **desktop owns sessions on disk.** It writes the frame records it receives, so recording works with any backend that speaks the protocol. In Phase 1 (no desktop yet), the Python prototype writes the same format directly.
- Python and C++ share the same **schemas** in `shared/schemas/`, validated in tests on both sides.

### Threading and frame-drop policy (vision service)

```
capture thread ──► in_q (maxsize 2) ──► inference thread ──► out_q (bounded 64) ──► asyncio writer
```
| Source | `in_q` full | Rationale |
|---|---|---|
| Live camera | **Drop oldest** (latest wins), `frames_dropped += 1` | Bounded latency beats completeness for live preview. Drops are counted and reported, never hidden. |
| Video file | **Block the reader** (backpressure, zero drops) | Offline processing should be deterministic and complete. |

`out_q` full: `preview_frame` messages are dropped first. `pose_result` messages are never dropped while recording. If they still cannot be sent, the service emits `error{code:"BACKPRESSURE"}` and the session is marked as having gaps.

### Timestamps

| Field | Meaning |
|---|---|
| `t_capture_ns` | Monotonic, session-relative. Camera: `time.monotonic_ns()` taken immediately after `grab()`. Video: media time derived from the decoder's frame index and stream timebase. Must be strictly increasing. |
| `source_frame_index` | Index from the source (camera grab counter / video frame number). Gaps reveal drops. |
| `t_processed_ns` | When inference finished. For latency diagnostics only. Never used as capture time. |

### Coordinate conventions (defined once, in `coords.py` / `coords.h`)

**Canonical xDMS frame:** right-handed, **+Y up**, **+X to the camera's right**, **+Z toward the camera**, units **metres**, origin at the **midpoint of the hips**. This matches BVH, OpenGL and Maya conventions.

| From → to | Transform |
|---|---|
| MediaPipe world landmarks (x right, y down, z away from camera, metres, hip origin) → canonical | `(x, -y, -z)` (two axes flipped, handedness preserved) |
| Canonical → Blender (Z up, -Y forward, metres) | `(x, -z, y)`, applied by the add-on (Phase 6) |
| Canonical → Unreal (Z up, left-handed, centimetres) | `(z·100, x·100, y·100)`. To be verified in Phase 9 against a named UE version. |
| 2D image landmarks | Normalized `[0,1]`, origin top-left, +y down. Stored **unmirrored**. Mirroring is a display option only. |

**Honesty rule:** every 3D value carries `estimated: true` at the session level, and the viewport shows an "Estimated 3D (monocular)" label. Root translation is not reconstructed in the MVP.

## Alternatives considered

| Option | Why not now |
|---|---|
| stdio instead of TCP | stdio is simpler, but it ties the service lifetime to one parent and makes "independently runnable" (spec Phase 2) and the test harness awkward. stdout is kept for the startup announcement and logs. |
| Pure Python UI (PySide6) | It would be faster to prototype, but the spec specifies a C++/Qt shell. It remains a fallback if C++ toolchain friction becomes blocking. |
| Qt Quick 3D viewport | GPL-only for open-source users (licence risk). A QOpenGLWidget stick skeleton is enough for the MVP. |
| Binary session format | Deferred until profiling shows a need, as the spec says. NDJSON is append-only and recoverable after a crash. |
| gRPC / ZeroMQ | Extra dependencies and licence surface with no MVP benefit. |

## Consequences

- Two runtimes to package (Phase 10). Model and backend swaps touch only `pose/`.
- Recording survives a vision-service crash (the desktop holds the file). It survives a desktop crash too: NDJSON is truncated to the last complete line on reopen, and the manifest status is `interrupted`.

## Proposed repository tree

Follows spec §4. Deviations are marked ★ with reasons.

```
xdegree-motion-studio/
  README.md  LICENSES.md
  docs/  architecture.md  phase0-audit.md  ipc-protocol.md  data-format.md
         calibration.md (Phase 4)  testing.md  roadmap.md
  desktop/  CMakeLists.txt  app/ ui/ capture/ timeline/ viewport/ export/ ipc/
            ★ tests/            (Qt Test for IPC framing and schema parsing)
  vision/   requirements.txt  ★ pyproject.toml
            src/xdms_vision/  ★ (importable package name)
                 service/ capture/ pose/ tracking/ filtering/ serialization/ coords.py
                 ★ prototype.py   (Phase 1 standalone viewer)
            tests/
            ★ models/README.md  (model files + SHA-256 + licence; binaries not committed)
  shared/   schemas/  sample_sessions/
  integrations/  blender/ (GPL, separate licence)  unreal/
  scripts/  setup_windows.ps1  run_dev.ps1  package_windows.ps1
  tests/    fixtures/ (with provenance README)  end_to_end/
```
