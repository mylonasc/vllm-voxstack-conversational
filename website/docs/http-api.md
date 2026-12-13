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
| GET | `/engines` | Observed inventory of configured speech engines; does not expose upstream URLs |
| GET,POST,PUT,DELETE | `/engines/{family}/{path}` | Raw custom-engine proxy for diagnostics; use the canonical speech routes in apps |
| WS | `/v1/realtime` | vLLM/OpenAI realtime proxy |
| WS | `/v1/stream` | Simplified raw-PCM streaming protocol |
| POST | `/v1/audio/transcriptions` | Batch file STT (multipart upload) |
| POST | `/v1/voices` | Upload a cloning reference sample for a compatible engine |
| POST | `/v1/audio/speech` | TTS synthesis; `stream:true` relays the selected upstream's stream format |

### Selecting a speech engine

`GET /engines` returns `data` rows with `id`, `role`, `runtime`, `default`,
`status`, `status_detail`, `model` (observed), `configured_model`,
`default_language`, and `capabilities` (including tasks, voices and languages
where available). The response's top-level `managed` flag indicates that the
gateway is using pinned `ENGINE_BINDINGS`.
Only offer ready engines with the required task. A configured engine can
be `loading`, `unavailable`, or report a `model_mismatch`.

Use the row's `id` as `engine`: a multipart field for transcriptions, a
JSON field for speech, or a query parameter for the realtime WebSockets.
Omit `engine` to use the configured default for that role. On a bound
route, optional `model` is an assertion, not a switch; a different model
returns HTTP 400 or closes the WebSocket. An unavailable binding returns
HTTP 503 on speech requests, with no fallback to another engine. WebSocket
routes require a ready vLLM realtime STT engine; for other STT engines use
the batch endpoint. With `ENGINE_BINDINGS` set, `/ready` requires every
configured binding to be ready and `/v1/models` lists only ready bindings.
Without it, requests that omit `engine` keep the legacy resident routing.

This `GET /engines` + `engine` selector is the shared discovery pattern for
all clients: the agent's `/v1/speech-options` and the browser demos' engine
pickers consume the same rows, so no per-engine code exists in any app
(APP-01..04). Observed rows carry no base URLs or port mappings — internal
addresses are stripped from the admin inventory; use the catalog's factory
host ports as the defaults.

Interactive schema: `http://127.0.0.1:8100/docs`.

## Admin (`:8101`)

Auth when `ADMIN_API_KEY` is set: `X-Admin-Key: <key>` or
`Authorization: Bearer <key>`. All `/api/*` except `/api/info` require it.

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/api/info` | Service info, public links, `auth_required` flag |
| GET | `/api/status` | Resident supervisors and metrics, plus a separate `gateway` inventory with readiness and observed model IDs |
| GET | `/api/logs` | Engine log tail (`?engine=stt\|tts&lines=N`) |
| GET | `/api/catalog` | Installable speech models from the factory, with separate gateway compatibility and supervisor-load flags |
| POST | `/api/models/load` | Load a catalog model with a vLLM/vLLM-Omni recipe for that slot (`{"model", "engine"?}` + supervisor overrides). Custom-harness IDs and invalid slot or override values are rejected (400). Unknown models and incompatible recipes return 422. Rejected loads never touch a supervisor. |
| POST | `/api/models/plan` | Dry-run factory actions and, for custom models, single-role `compose_commands` to run locally (400/422 on bad input) |
| POST | `/api/models/unload` | Stop the engine, free the GPU |
| POST | `/api/models/restart` | Restart with current arguments |

Target the TTS engine with `"engine": "tts"`; omit it for STT. Plan preview
validates the same slot and supervisor overrides without contacting a
supervisor. A custom engine may appear in a plan, but the admin load route
will not apply it. The dashboard displays the preview commands but never runs
them. The catalog's factory host ports are defaults, not observed port mappings.
