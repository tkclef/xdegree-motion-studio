# Phase 1 Report — Python vision prototype

Date: 1 Dec 2026 · Environment: Claude Linux workspace (Python 3.13.18, OpenCV 5.0.0, MediaPipe 0.10.32, no camera, no GPU, no pose model)

## Objective
A standalone Python prototype that opens a webcam or video, runs MediaPipe Pose, draws the skeleton, shows FPS and confidence, shuts down cleanly with clear errors, and records sessions in the Phase 0 format. No desktop UI yet.

## What was built (`vision/src/xdms_vision/`)

| Module | Responsibility |
|---|---|
| `capture/sources.py` | `VideoFileSource` (decoder media time, with frame-index fallback) and `CameraSource` (monotonic timestamp at `grab()`, `BUFFERSIZE=1`, selectable backend, 5 s stall detection), plus `probe_cameras` |
| `capture/pipeline.py` | Capture thread + queue of 2. **Live: drop oldest, counted. Video: backpressure, zero drops.** Source errors are re-raised to the consumer. |
| `pose/base.py` | `PoseEstimator` interface, `PoseResult` (None when no person), `EstimatorInfo` |
| `pose/mediapipe_estimator.py` | Tasks-API `PoseLandmarker` in VIDEO mode. World landmarks converted to canonical. Model SHA-256 recorded. |
| `pose/synthetic.py` | **Test-only** deterministic skeleton (ignores the image), clearly labelled |
| `tracking/quality.py` | Rolling FPS, low-confidence body joints, detection rate |
| `serialization/` | Frame records, schema loading, `SessionWriter` (validates as it writes, atomic manifest) and `SessionReader` (line-numbered errors, crash-tail recovery) |
| `coords.py` | Single coordinate-convention module |
| `draw.py`, `prototype.py` | Overlay/HUD and CLI (recording toggle, mirror, headless mode, summary JSON, exit codes) |

## Commands run and results (actually executed)

| Command | Result |
|---|---|
| `cd vision && python3 -m pytest -q` | **45 passed, 2 skipped** (the skipped tests need the pose model and/or a person clip) |
| `ruff check src tests ../scripts` | All checks passed |
| `mypy src` (Python 3.12 target) | No issues in 19 source files |
| Manual: prototype on a 3000-frame clip, SIGINT after 0.8 s | Exit 130. Session saved with 239 frames, status `interrupted`, reloads cleanly. |
| Manual: overlay rendered to PNG and inspected | Skeleton, confidence colours (red low-confidence left foot), HUD, REC and SYNTHETIC label all correct. Sides not mirrored. |
| `python3 scripts/make_sample_session.py` | Wrote `shared/sample_sessions/synthetic_wave.xdms` (90 frames, 3 null frames). Loaded by a test. |

## Gate A status

| ID | Test | Status |
|---|---|---|
| A1 | Serialization, schema, coords, null-on-no-detection | ✅ Passed here |
| A2 | Video timestamps strictly increasing, correct frame count | ✅ Passed here (generated clips) |
| A3 | Real pose on a video with a person | ⏳ **Not run.** No model available in this workspace. Test written: `test_mediapipe_detects_person_in_clip`. |
| A4 | Webcam + clean release | ⏳ **Not run.** No camera here. Your manual check is needed. |
| A5 | Missing camera / bad path / corrupt video / missing model → clear message, non-zero exit, no traceback | ✅ Passed here |
| A6 | `--record` writes a schema-valid session | ✅ Passed here |

## Your Windows smoke checklist (≈10 min)
1. `scripts\setup_windows.ps1`. Report any pip failure verbatim.
2. Put `pose_landmarker_full.task` in `vision\models\`. Run `scripts\run_dev.ps1 -Test` and expect **0 failures**. The blank-frame model test should now run.
3. Optional: `$env:XDMS_TEST_VIDEO="C:\path\clip.mp4"; scripts\run_dev.ps1 -Test` runs the real-person test.
4. `scripts\run_dev.ps1 --camera 0 --record sessions`. Check: skeleton follows you; FPS shows; covering a leg turns it red/amber and lists it; `r` → REC; `r` again prints "saved"; `q` exits and the camera light turns off.
5. Run `--camera 5` (no such camera). Expect a readable error and exit code 3.

## Known limitations / open items
- **Not verified on Windows, with a webcam, or with the real model.** Treat A3/A4 as open until you report back.
- Pins come from this Linux workspace. MediaPipe/OpenCV wheels for Windows + Python 3.12 may need adjusting.
- Webcam names are not shown (OpenCV only exposes indices). Names come from Qt in Phase 3.
- Monocular 3D is estimated. Root translation is not reconstructed. The prototype shows 2D only; the 3D viewport is Phase 4.
- Processing FPS on your CPU is unknown until measured.

## Next phase prerequisites (Phase 2: versioned vision service + IPC)
Gate A items A3/A4 confirmed on your machine (or explicit approval to proceed without them).
