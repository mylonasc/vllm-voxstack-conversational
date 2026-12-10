# Contract: Transcribe (batch/offline STT, native) — v0.2.0

`POST /v1/audio/transcriptions`. Batch dispatches **natively**; replaying a
file through a realtime socket is forbidden.

## Request (multipart/form-data)

| Field | Required | Semantics |
| - | - | - |
| `file` | yes | One audio clip; server decodes (ffmpeg-equivalent) to PCM16 mono internally. |
| `model` | yes | Engine id from `GET /v1/models`; routed by capability, not by name. |
| `language` | no | BCP-47 tag (e.g. `en`); backends that ignore it must declare `languages: []` for it and the gateway rejects upfront. |
| `prompt` | no | Hotword/context hint; passed through only when `hotwords` is declared. |
| `response_format` | no | `json` (default) or `verbose_json` (adds `words`/`segments` when supported). |
| `extras.*` | no | Engine-specific fields, accepted only when listed in `capabilities().extras`. |

## Response (`application/json`)

| Field | Semantics |
| - | - |
| `text` | Final transcript; never carries markup or perception data. |
| `language` | Detected or requested language, when known. |
| `duration` | Clip length in seconds, when known. |
| `segments` | Structured segments `[{id, text, start, end, speaker?, channel?, language?, is_final}]`; present only when `timestamps: segment` is declared. |
| `words` | Word timestamps `[{word, start, end}]`; present only when `timestamps: word` is declared. |
| `perception` | Optional `[{name, labels|value}]` acoustic observations with declared vocabularies; omitted by backends without classifiers. |

## Progressive mode (optional)

Same endpoint with `Accept: text/event-stream` emits `TranscriptionDelta`
frames (`{segment_id, revision, text, is_final}`) then a final result object.
A higher `revision` for one `segment_id` replaces its text; clients must not
assume append-only deltas.

## Errors

Typed per `errors.md`; notably `unsupported_language` (rejected before
dispatch), `bad_audio`, `audio_too_long`, `engine_loading` (503 + `Retry-After`), `engine_overloaded` (429 + depth).
