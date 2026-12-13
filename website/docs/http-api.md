---
title: HTTP API reference
---

# HTTP API reference

Two surfaces: the **gateway** (`:8100`, speech APIs) and the **admin**
dashboard (`:8101`, status + control plane).

## Gateway (`:8100`)

Auth when `SERVICE_API_KEY` is set: `Authorization: Bearer <key>` or
`X-API-Key: <key>`. Unset means open (local default).

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/ready` | Whether engines are serving |
| GET | `/v1/models` | OpenAI-compatible model listing (capability payloads) |
| GET | `/engines` | Shared engine inventory: custom families (role/runtime/URL) + resident voxtral/qwen3-tts slots (role/runtime/URL/model) |
| GET,POST,PUT,DELETE | `/engines/{family}/{path}` | Single-front-door proxy to a custom engine (diagnostics; apps use canonical STT/TTS routes) |
| WS | `/v1/realtime` | Transparent vLLM/OpenAI realtime proxy |
| WS | `/v1/stream` | Simplified raw-PCM streaming protocol |
| POST | `/v1/audio/transcriptions` | Batch file STT (ffmpeg-converted, `transcription.done` collected) |
| POST | `/v1/voices` | Voice listing for the TTS engine |
| POST | `/v1/audio/speech` | TTS synthesis (`stream:true` relays vLLM-Omni SSE as base64 PCM) |

Interactive schema: `http://127.0.0.1:8100/docs`.

## Admin (`:8101`)

Auth when `ADMIN_API_KEY` is set: `X-Admin-Key: <key>` or
`Authorization: Bearer <key>`. All `/api/*` except `/api/info` require it.

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/api/info` | Service info, public links, `auth_required` flag |
| GET | `/api/status` | Supervisor + vLLM aggregation (both engines, metrics) |
| GET | `/api/logs` | Engine log tail (`?engine=stt\|tts&lines=N`) |
| GET | `/api/catalog` | Multi-model catalog with gateway compatibility |
| POST | `/api/models/load` | Load a catalog model with a vLLM/vLLM-Omni recipe for that slot (`{"model", "engine"?}` + supervisor overrides). Custom-harness IDs and invalid slot or override values are rejected (400). Unknown models and incompatible recipes return 422. Rejected loads never touch a supervisor. |
| POST | `/api/models/plan` | Dry-run preview of a load (factory actions, 400/422 on bad input) |
| POST | `/api/models/unload` | Stop the engine, free the GPU |
| POST | `/api/models/restart` | Restart with current arguments |

Target the TTS engine with `"engine": "tts"`; omit it for STT. Plan preview
validates the same slot and supervisor overrides without contacting a
supervisor. A custom engine may appear in a plan, but the admin load route
will not apply it; use the factory Compose workflow instead.
