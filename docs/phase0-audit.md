# Phase 0 — Repository & Environment Audit

Date: 30 Nov 2026 · Spec: *xDegree Motion Studio Claude Build Roadmap v1.0* · Status: **awaiting approval**

## 1. Where this audit ran (important)

This audit ran in **Claude's Linux cloud workspace, not on your Windows development machine.**
The results below show what Claude can build and test here. They say nothing about your PC. Run
section 4 on your Windows machine and paste the output back before Phase 3 (C++/Qt) begins.

## 2. Repository state

| Item | Finding |
|---|---|
| Existing repository | None. Only the build spec PDF was supplied. |
| Risk of overwriting user work | None. `xdegree-motion-studio/` was created fresh. |
| Files created in Phase 0 | Documentation and JSON schemas only. No implementation code. |

## 3. Workspace environment (measured)

| Component | Found | Impact |
|---|---|---|
| OS | Linux x86_64 (Ubuntu 24.04 userland) | Not the target OS. Windows-specific behaviour is unverified. |
| CPU / RAM / GPU | 2 vCPU Xeon, 7 GB, **no GPU** | Fine for unit tests. Not a meaningful performance baseline. |
| Python | 3.13.18 | MediaPipe imports. Pin 3.12 on Windows (see matrix). |
| OpenCV (`cv2`) | 5.0.0, FFmpeg backend YES | Video-file decoding is testable here. |
| MediaPipe | 0.10.32, **legacy `mp.solutions` API absent**; Tasks API `PoseLandmarker` present | Must use the Tasks API. Many online tutorials will not work. |
| Pose model (`pose_landmarker_*.task`) | **Not present**, and the download host is blocked by the workspace network policy | **Cannot run pose inference here** until a model file is supplied. |
| numpy / jsonschema / pytest | 2.5.3 / 4.26.0 / 9.1.1 | Schema and serialization tests can run here. |
| C++ toolchain | g++ 13.3, CMake 3.28.3 | Can compile non-UI C++ here. MSVC is unverified. |
| Qt | **Qt 6 absent**. Only Qt 5.15 runtime libraries are present. | The Qt 6 desktop shell cannot be built or tested here. |
| Camera devices | **None** (`/dev/video*` absent) | Live webcam capture must be tested on your machine. |
| Package installs (pip/npm) | Blocked for this account | Work only with what is installed, or enable network access in settings. |

## 4. Commands to run on your Windows machine (paste output back)

```powershell
systeminfo | findstr /B /C:"OS Name" /C:"OS Version" /C:"Total Physical Memory"
wmic cpu get name; wmic path win32_VideoController get name
py -0p                              # installed Pythons
cmake --version; ninja --version
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationVersion
Get-ChildItem C:\Qt -Directory -ErrorAction SilentlyContinue   # Qt installs
Get-PnpDevice -Class Camera,Image -PresentOnly | Select FriendlyName,Status
git --version
```

## 5. Dependency & toolchain matrix

Versions are **proposed pins**. Each will be confirmed against what installs cleanly on your machine before it is frozen in `requirements.txt` / CMake.

| Dependency | Proposed version | Licence | Status / what to verify |
|---|---|---|---|
| Python (vision service) | 3.12.x (64-bit) | PSF | Confirm that the MediaPipe wheel exists for the chosen version on Windows. |
| mediapipe | 0.10.x (pin exact after Windows install test) | Apache-2.0 | The API changes between minor versions (legacy API already removed). Pin exactly. |
| Pose model `pose_landmarker_full.task` (+ `lite`, `heavy`) | Record file SHA-256 in each session | Apache-2.0 per Google model card | **Verify the model card terms before redistribution.** Bundle with notice. Do not download at runtime. |
| opencv-python | 4.10–4.12 line on Windows (5.0 seen here) | Apache-2.0 | Wheels bundle **FFmpeg (LGPL)**. H.264/HEVC decoding has patent implications in some jurisdictions. Review for distribution. |
| numpy | 2.x | BSD-3 | — |
| jsonschema | 4.x | MIT | Used for tests and session validation. |
| pytest | 8/9.x | MIT | Dev only. |
| Qt | 6.8 LTS | LGPL-3.0 / GPL / commercial | Use **only LGPL modules** (Core, Gui, Widgets, Network, OpenGL, OpenGLWidgets) and link dynamically. **Avoid Qt Quick 3D and Qt Charts, which are GPL-3.0 for open-source users.** |
| MSVC | VS 2022 Build Tools 17.x | Microsoft EULA | — |
| CMake / Ninja | ≥ 3.27 / ≥ 1.11 | BSD-3 / Apache-2.0 | — |
| C++ JSON | Qt `QJsonDocument` (no extra dependency) | LGPL (Qt) | Switch to nlohmann/json (MIT) only if profiling requires it. |
| Blender (Phase 6) | 4.2 LTS, then 4.5 LTS | GPL-2.0+ | **Add-on code that imports `bpy` must be GPL-compatible.** License `integrations/blender/` as GPL separately from the main app. |
| FBX (later) | Autodesk FBX SDK | Proprietary EULA | Deferred. BVH comes first, as the spec says. |
| Unreal (Phase 9) | Version to be named when tested | Epic EULA | Plugin source falls under the Unreal EULA. Keep it isolated in `integrations/unreal/`. |
| Packaging (Phase 10) | PyInstaller or embedded CPython + windeployqt | GPL with bootloader exception / PSF / Qt | Decide in Phase 10. Generate a full transitive licence report. |

Blocking licence uncertainty: **none for development.** Before any distribution: confirm the Qt module list, the MediaPipe model terms, the FFmpeg/codec position, and Blender add-on GPL separation.

## 6. Risks

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| R1 | **Monocular 3D ambiguity.** MediaPipe "world" landmarks are a learned guess of hip-centred 3D. Depth flips during turns. There is no global translation and no measured scale. | High | Store all 3D as `estimated`. Keep 2D image evidence alongside. Do not derive root translation in the MVP. Document what can and cannot be inferred (`docs/calibration.md`, Phase 4). |
| R2 | Occlusion and low confidence | High | Store per-landmark visibility and presence. A missing detection is `null`, never interpolated at capture time. Gap filling happens only in Phase 5 and is flagged. |
| R3 | MediaPipe API churn | Medium | All MediaPipe calls live behind a `PoseEstimator` interface. Pin the version exactly. Record the model name and hash per session. |
| R4 | Webcam timestamps on Windows: driver buffering, MSMF vs DirectShow, variable frame rate | Medium | Timestamp at grab with `time.monotonic_ns()`. Set `CAP_PROP_BUFFERSIZE=1` where supported. Make the backend selectable. Measure inter-frame jitter. |
| R5 | Camera names: OpenCV enumerates by index only | Medium | Desktop lists names through `QMediaDevices`. Index mapping between Qt and OpenCV is not guaranteed. The service probes indices and reports resolution; the user confirms with the preview. Revisit in Phase 3. |
| R6 | CPU-only performance | Medium | Default to the `full` model. Offer `lite`. Live capture uses a latest-frame-wins queue (size 2) so latency stays bounded. Report processing FPS and dropped-frame count. |
| R7 | Preview bandwidth over IPC (JPEG/base64 in JSON) | Low–Med | Throttle to ≤15 fps at ≤640 px. Profile in Phase 2. Move to a binary side channel or shared memory only if measurements require it. |
| R8 | Orphaned Python process on Windows if the desktop crashes | Medium | Use a Windows Job Object (kill-on-close), heartbeat ping, and service self-exit when the client socket closes. |
| R9 | Model and sample-clip redistribution rights | Medium | Only use clips you own or that have explicit licences. Record their provenance in `tests/fixtures/README.md`. |
| R10 | **This workspace cannot run inference, a camera or Qt 6** | High for verification | Python logic is unit-tested here with synthetic/recorded pose data. Gates A–C must be confirmed by you on Windows. Claude will never report an untested item as passed. |
