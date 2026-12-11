# Licences and third-party notices

Project licence: **to be decided by the owner** (currently all rights reserved). Exception: `integrations/blender/` must be GPL-compatible because it imports `bpy` (see docs/phase0-audit.md).

## Third-party dependencies (Phase 1, vision service)

| Package | Pinned version | Licence | Notes |
|---|---|---|---|
| mediapipe | 0.10.32 | Apache-2.0 | Tasks API (PoseLandmarker) |
| Pose Landmarker model (`.task`) | not bundled | Per Google model card, **verify** | Supplied manually; see vision/models/README.md |
| opencv-python | 5.0.0.93 | Apache-2.0 | Wheel bundles FFmpeg (LGPL-2.1). Codec patent review needed before distribution. |
| numpy | 2.5.3 (Python >=3.12) or 2.4.6 (3.11) | BSD-3-Clause | |
| jsonschema | 4.26.0 | MIT | |
| referencing | 0.37.0 | MIT | |
| pytest (dev) | 9.1.1 | MIT | dev only |
| ruff, mypy (dev) | unpinned | MIT | dev only |

A full transitive licence report (including mediapipe's own dependencies such as protobuf, absl and flatbuffers) will be generated in Phase 10, before any distribution.
