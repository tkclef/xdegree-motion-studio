# Session Data Format — `xdms.session` v1 (proposal)

A session is a folder:

```
2026-11-30_1804_take01.xdms/
  manifest.json        # shared/schemas/session-manifest.schema.json
  frames.ndjson        # one frame record per line, shared/schemas/frame-record.schema.json
  hands.ndjson         # optional (--hands): one record per body frame, shared/schemas/hand-record.schema.json
  source/              # optional: copy of the input video (only if the user opts in)
  exports/             # BVH etc. (Phase 5+)
```

## Why NDJSON

It is append-only, human-readable and diffable, and it survives crashes. On reopen, a partial last line is truncated and reported, and the manifest `status` becomes `interrupted`. A compact binary format will be considered only after profiling (spec §3).

## Manifest (key fields)

| Field | Notes |
|---|---|
| `schema` | `"xdms.session/1"` |
| `status` | `recording` → `complete`, or `interrupted` |
| `app` / `estimator` | App version. Model name, file, **SHA-256**, MediaPipe version, variant. |
| `source` | Camera (index, backend, resolution, nominal fps) or video (path, SHA-256, resolution, fps, frame count). |
| `landmark_set` | `"mediapipe_pose_33"` plus ordered joint names. |
| `coordinates` | Canonical frame description (Y-up, right-handed, metres, hip origin) and `world_3d: "estimated_monocular"`. |
| `calibration` | `{"type":"none"}` in the MVP. Intrinsics and lens distortion come later. |
| `stats` | Written at finalise: frame count, detected count, dropped frames, duration, mean processing FPS. |

## Frame record

```json
{"frame_index":0,"source_frame_index":0,"t_capture_ns":0,"t_processed_ns":31250000,
 "detected":true,
 "image_landmarks":[[0.51,0.22,-0.31,0.998,0.999], ...33 rows],
 "world_landmarks":[[0.01,0.62,-0.05,0.998,0.999], ...33 rows]}
```
- `image_landmarks` rows: `[x, y, z_rel, visibility, presence]`. x and y are normalized image coordinates (unmirrored). `z_rel` is MediaPipe's relative depth with no unit.
- `world_landmarks` rows: `[x, y, z, visibility, presence]` in **canonical** metres (already converted by `coords`). These are estimated values.
- `detected:false` → both arrays are `null`. Positions are **never invented**.

## Validation rules (enforced on save and on load)

1. `frame_index` = 0,1,2,… with no gaps (gaps in `source_frame_index` are allowed and mean drops).
2. `t_capture_ns` is strictly increasing. `source_frame_index` is strictly increasing.
3. Arrays have exactly 33 rows of 5 finite numbers. Visibility and presence are in [0,1].
4. The manifest `stats.frame_count` matches the line count when `status=complete`.
5. Any violation produces a readable error naming the file, line and rule. A file is never half-loaded silently.

## Hands (optional, `hands.ndjson`)

One line per **body** frame with the same `frame_index` and `t_capture_ns` (so sync is explicit), each holding 0-2 hands:
`{"frame_index":0,"t_capture_ns":0,"hands":[{"handedness":"right","score":0.98,"image_landmarks":[[x,y,z]*21],"world_landmarks":[[x,y,z]*21]}]}`

- `handedness` is the **performer's own** hand (MediaPipe's mirrored-image labels are swapped).
- `image_landmarks`: normalized, unmirrored, z relative. `world_landmarks`: canonical axes, metres, **hand-centred** (not body-relative), **estimated**.
- `hands: []` means no hand was detected. Positions are never invented. Loading checks every hand line against its body frame (`hands_match_body`). A cut-off final line is tolerated.
- The manifest gains `"hands": {"enabled": true, "estimator": {...model name, SHA-256...}}`.
