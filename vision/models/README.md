# Pose models

The app **never downloads models at runtime**. Put model files here manually. Model binaries are not committed to git (see `.gitignore`).

| File | Use | Source |
|---|---|---|
| `pose_landmarker_full.task` | **Default** | Google MediaPipe, Pose Landmarker model page (MediaPipe Solutions guide → Pose landmark detection → Models) |
| `pose_landmarker_lite.task` | Faster, less accurate (`--variant lite`) | same page |
| `pose_landmarker_heavy.task` | Slowest, most accurate (`--variant heavy`) | same page |
| `hand_landmarker.task` | Finger tracking (`--hands`): 21 points per hand, up to 2 hands | MediaPipe Hand Landmarker model page |

Steps:
1. Download the `.task` file(s) from the official MediaPipe page and save them in this folder.
2. Read the model card linked from that page. Record its licence here before you distribute anything (Phase 10).
3. Run the tests. The real-model tests stop being skipped once `pose_landmarker_full.task` is present.

You can also point to a model elsewhere with `--model PATH` or the `XDMS_POSE_MODEL` environment variable (used by tests).

Every recorded session stores the model **file name and SHA-256**, so you can always tell which model produced it.

| Model file | SHA-256 | Licence (verify) | Date added |
|---|---|---|---|
| *(none yet)* | | | |

Direct download link (PowerShell, from the repo root; not tested from Claude's workspace, which blocks that host):

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "vision\models\hand_landmarker.task"
```
Use `--hand-model PATH` or `XDMS_HAND_MODEL` to point elsewhere.
