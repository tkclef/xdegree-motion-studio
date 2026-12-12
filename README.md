# xDegree Motion Studio

An original, local-first markerless motion-capture desktop app: camera or video → body pose → 3D stick skeleton → timestamped sessions → BVH / Blender / Unreal (later phases).

**Status: Phase 1 (Python vision prototype) implemented. Awaiting your Windows verification and approval for Phase 2.**

## Quick start (Windows, PowerShell, from the repo root)

```powershell
# 1. One-time setup: creates .venv with Python 3.12 and installs pinned dependencies
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

# 2. Put the pose model in place (manual download, see vision\models\README.md)
#    vision\models\pose_landmarker_full.task

# 3. Run the tests
scripts\run_dev.ps1 -Test

# 4. Try it
scripts\run_dev.ps1 --list-cameras
scripts\run_dev.ps1 --camera 0 --record sessions                 # live webcam; press r to record
scripts\run_dev.ps1 --camera 0 --backend dshow                   # if the default backend fails
scripts\run_dev.ps1 --video C:\clips\walk.mp4 --record sessions --record-on-start
scripts\run_dev.ps1 --video C:\clips\walk.mp4 --no-display --record sessions --summary-json -
```

Linux/macOS equivalent: `python -m venv .venv && . .venv/bin/activate && pip install -r vision/requirements-dev.txt && pip install -e vision`, then `cd vision && pytest`, then `python -m xdms_vision.prototype ...`.

### Using VS Code
Open the repo folder (**File → Open Folder**) and accept the recommended extensions. Then:
- **Terminal → Run Task → Setup** (first time only). Afterwards, choose the `.venv` interpreter if VS Code asks.
- **Testing** panel (flask icon): run or debug individual tests.
- **Run and Debug** panel (F5): *Webcam – real tracking*, *Webcam – synthetic skeleton*, *Video file*, *List cameras*. Breakpoints work.

**Window keys:** `q`/`Esc` quit · `r` start/stop recording (needs `--record DIR`) · `m` mirror the preview (display only; recorded data is never mirrored) · `f` fullscreen. Preview width: `--display-width 1600`.

**No model yet?** Add `--estimator synthetic` to exercise the whole pipeline. It draws a **fake waving skeleton** that ignores the image. It is labelled "SYNTHETIC TEST DATA" on screen and in the session file.

### Mirrored camera? (`--flip`)
Some webcams or drivers deliver a mirrored (selfie-style) picture. Add `--flip` to un-mirror it **before** tracking and recording, so the saved data and the left/right hand labels are correct (`scripts\run_dev.ps1 --camera 0 --hands --flip`). The `m` key only mirrors the preview and never changes the data. Quick test: raise your **right** hand. In a correct (un-mirrored) picture it appears on the **left** side of the window and is tagged `R`.

### Finger tracking (`--hands`)
```powershell
# one-time: download the hand model (see vision\models\README.md)
scripts\run_dev.ps1 --camera 0 --hands --record sessions
```
Tracks up to two hands, 21 points each (every finger joint), drawn in per-finger colours with an `L`/`R` tag. `L`/`R` is **your own** left/right hand. Check it once by raising your right hand. Recorded to `hands.ndjson` next to the body data, synced frame by frame. Hands cost extra CPU, so expect a lower frame rate. Tips for sign language: face the camera, keep both hands in view, good light, plain background, and avoid fully overlapping fingers.

### What you see
- Skeleton coloured by per-joint visibility: green ≥ 0.8, amber ≥ 0.5, red < 0.5.
- HUD: input FPS, processed FPS, frames dropped, queue depth, person detected/not, list of low-confidence joints, REC indicator.

### Exit codes
`0` ok · `1` internal · `2` usage · `3` camera/video unavailable · `4` model failed to load · `5` decode error · `6` session format error · `130` Ctrl-C (any recording is still saved, marked `interrupted`).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ERROR [SOURCE_UNAVAILABLE]: Camera 0 could not be opened` | Close Teams/Zoom/browser tabs using the camera. Try `--list-cameras`, another index, or `--backend dshow` / `--backend msmf`. Check Windows Settings → Privacy → Camera → allow desktop apps. |
| `ERROR [MODEL_LOAD_FAILED]: Pose model not found` | Download `pose_landmarker_full.task` into `vision\models\`, or pass `--model PATH`. |
| `pip` cannot find a pinned version | The pins were tested on Linux/Python 3.13. Send the error output and the pins will be adjusted for Windows/3.12. |
| Low processed FPS | Use `--variant lite`, lower resolution (`--width 640 --height 480`), and better lighting. Dropped frames are expected and counted in live mode. |
| Session won't load | The error names the file, line and rule that failed (e.g. `frames.ndjson:42 ... [rule: t_capture_monotonic]`). |

## Repository map

| Path | Contents |
|---|---|
| `vision/src/xdms_vision/` | `capture/` (sources, bounded pipeline) · `pose/` (MediaPipe + synthetic) · `tracking/` (FPS, confidence) · `serialization/` (records, sessions, schemas) · `coords.py` · `draw.py` · `prototype.py` |
| `vision/tests/` | 47 tests (45 run without a model; 2 need the model or a person clip) |
| `shared/schemas/` | JSON Schemas for frame records, session manifest, IPC envelope |
| `shared/sample_sessions/` | `synthetic_wave.xdms`: golden **synthetic** session |
| `scripts/` | `setup_windows.ps1`, `run_dev.ps1`, `make_sample_session.py` |
| `docs/` | Audit, architecture (ADR-001), IPC protocol, data format, test plan, phase reports |

## Honest limitations
A single RGB camera gives 2D evidence. All 3D is **estimated**, with no measured depth, scale or root translation. Occluded joints are reported as low confidence or missing, never invented. All processing is local, with no network access or telemetry.
