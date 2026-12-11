# IPC Protocol — `xdms.ipc` v1 (proposal)

Transport: TCP on `127.0.0.1` only, ephemeral port. Framing: one UTF-8 JSON object per line (`\n`), max 4 MiB per line. Machine schema: `shared/schemas/ipc-message.schema.json`.

## Startup handshake

1. The desktop launches `python -m xdms_vision.service --port 0`.
2. The service prints one line to stdout: `{"xdms_service":"ready","port":53127,"token":"<random 128-bit hex>","protocol":1}`
3. The desktop connects and sends `hello` with the token. The service answers `hello_ack` with its version, model info and capabilities, or `error{code:"AUTH"|"PROTOCOL_MISMATCH"}` followed by a close.
4. Only one client is allowed at a time. A second connection gets `error{code:"BUSY"}`.

## Envelope (every message)

```json
{"v":1, "type":"pose_result", "seq":1042, "re":null, "t_send_ns":123456789, "payload":{...}}
```
| Field | Rule |
|---|---|
| `v` | Protocol major version. A receiver rejects unknown majors. Unknown *fields* are ignored, so minor additions are safe. |
| `seq` | Per-sender, strictly increasing. |
| `re` | `seq` of the request this message answers. `null` for unsolicited messages. |
| `t_send_ns` | Sender's monotonic clock. Diagnostics only. |

## Message types

| Direction | type | Payload (key fields) |
|---|---|---|
| C→S | `hello` | `token`, `client_version` |
| S→C | `hello_ack` | `service_version`, `estimator{name,model_file,model_sha256,mediapipe_version}`, `capabilities[]` |
| C→S | `list_sources` | — |
| S→C | `sources` | `cameras[{index,backend,width,height,fps}]` |
| C→S | `select_source` | `{kind:"camera",index,backend?,width?,height?,fps?}` or `{kind:"video",path}` |
| S→C | `source_info` | `kind, width, height, nominal_fps, frame_count?, duration_ms?, path_sha256?` |
| C→S | `start_capture` | `preview{enabled,max_fps,max_width}`, `model_variant:"lite"|"full"|"heavy"` |
| C→S | `stop_capture` | — |
| S→C | `pose_result` | One **frame record** exactly as defined in `frame-record.schema.json` |
| S→C | `preview_frame` | `frame_index, jpeg_base64` (throttled, droppable) |
| S→C | `status` | `state:"idle"|"opening"|"capturing"|"eos"|"stopping"`, `fps_in, fps_processed, frames_dropped, queue_depth, low_confidence_joints[]` (≈2 Hz) |
| S→C | `error` | `code, message, recoverable:bool, detail?` |
| either | `ping` / `pong` | Heartbeat every 1 s. No pong within 5 s → the peer is considered dead. |
| C→S | `shutdown` | — → S sends `shutdown_ack`, releases the camera, exits 0 within 2 s |

Recording is **not** a service message. The desktop records the `pose_result` stream it receives (see architecture).

## Error codes

`AUTH`, `PROTOCOL_MISMATCH`, `BUSY`, `BAD_REQUEST`, `SOURCE_UNAVAILABLE` (camera busy or missing), `DECODE_ERROR`, `MODEL_LOAD_FAILED`, `BACKPRESSURE`, `INTERNAL`. Each `message` is written for the user, e.g. *"Camera 0 could not be opened. It may be in use by another app (Teams, Zoom, browser)."*

## Shutdown and failure semantics

- The client socket closes without `shutdown` → the service stops capture and exits (prevents orphans).
- The service crashes → the desktop sees EOF and shows the error with a "Restart service" action. Any open recording is finalised as `interrupted`.
