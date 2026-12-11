# MVP Milestones & Acceptance Tests

Phase numbering follows the spec's §7 prompt plan. MVP = Phases 1–4 (release "MVP / Phase 1" in spec §2).
**Where:** ☁ = verifiable in Claude's workspace · 🖥 = must be verified by you on Windows.

## Phase 1 — Python vision prototype (Gate A) — implemented, see docs/phase1-report.md

| ID | Test | Where |
|---|---|---|
| A1 | `pytest vision/tests` passes: frame-record serialization round-trip, schema validation, coordinate conversion `(x,-y,-z)`, null-on-no-detection | ☁ |
| A2 | Video-file source yields strictly increasing `t_capture_ns` and correct frame count on a fixture clip | ☁ (needs a fixture clip) |
| A3 | Prototype runs pose on a video with a person, draws the skeleton, shows FPS and per-joint visibility | ☁ only if a model file is supplied · 🖥 |
| A4 | Webcam opens, landmarks render, Esc/Ctrl-C releases the camera cleanly | 🖥 |
| A5 | Missing camera, bad video path and missing model each produce a clear message and exit code ≠ 0 (no traceback dump) | ☁ |
| A6 | Prototype `--record` writes a session that validates against the schemas | ☁ |

## Phase 2 — Vision service + IPC (Gate B)

| ID | Test | Where |
|---|---|---|
| B1 | Protocol tests: every message type validates. Wrong token → `AUTH`. Wrong `v` → `PROTOCOL_MISMATCH`. | ☁ |
| B2 | Python harness client: hello → select video → start → N `pose_result` → stop → shutdown, exit 0 | ☁ (with model) |
| B3 | Live-mode drop policy: with a deliberately slow fake estimator, `in_q` never exceeds 2 and `frames_dropped` > 0 is reported | ☁ |
| B4 | Video mode: zero drops, all frames processed in order | ☁ |
| B5 | Client disconnect → service exits within 2 s, camera released | ☁ / 🖥 |
| B6 | 10-minute soak: RSS growth < 50 MB, queue depth bounded | ☁ (fake source) |

## Phase 3 — C++/Qt shell

| ID | Test | Where |
|---|---|---|
| C1 | Configures and builds with MSVC + Qt 6.8 + CMake per README | 🖥 |
| C2 | Qt Test: NDJSON framing (split/merged packets), envelope parsing, version rejection | ☁ only if Qt 6 can be provided · 🖥 |
| C3 | Smoke checklist: launch → service auto-starts → choose camera/video → preview, FPS and drop count visible → stop → quit leaves no python.exe running | 🖥 |
| C4 | UI stays responsive (window drag/resize) during capture. Inference never runs on the UI thread. | 🖥 |
| C5 | Killing python.exe mid-capture shows an error with a Restart action | 🖥 |

## Phase 4 — 3D skeleton + sessions (Gate C)

| ID | Test | Where |
|---|---|---|
| D1 | Record → stop → save → reopen → replay shows the same frames at the recorded timing | 🖥 (logic ☁) |
| D2 | Loader rejects: non-monotonic timestamps, wrong row count, NaN, bad schema version, each with a readable error naming the line | ☁ |
| D3 | A truncated `frames.ndjson` (simulated crash) reopens as `interrupted` with all complete frames | ☁ |
| D4 | Viewport shows an axis gizmo (X red right, Y green up, Z blue toward the viewer) and an "Estimated 3D" label | 🖥 |
| D5 | A golden sample session in `shared/sample_sessions/` loads in both Python and C++ | ☁ / 🖥 |

## Prerequisites before Phase 1 can be fully verified

1. **A pose model file**: `pose_landmarker_full.task` from Google's MediaPipe model page. Either attach it here or turn on network access for this account.
2. **A short test clip (5–15 s) of one person, full body**, that you have rights to use. Either attach it or allow me to pick a CC-licensed clip once network access exists.
3. Without these, I can still build Phase 1 and test everything except real inference (A3/A4), using recorded/synthetic pose data.
