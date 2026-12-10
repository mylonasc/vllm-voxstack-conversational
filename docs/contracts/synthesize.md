# Contract: Synthesize (complete-text + incremental TTS) — v0.2.0

## Complete text: `POST /v1/audio/speech`

JSON body:

| Field | Required | Semantics |
| - | - | - |
| `model` | yes | Engine id from `GET /v1/models`. |
| `input` | yes | Full utterance text for this turn. |
| `voice` | yes | Catalog name, `clone:<id>` reference, or declared `VoiceRef` kind serialized as string. |
| `language` | no | BCP-47 tag; rejected upfront when unsupported. |
| `style` | no | Delivery style; accepted only when declared in `extras`. |
| `response_format` | no | `wav` (default) or `pcm`. |
| `stream` | no | `false` (default) → single body; `true` → SSE deltas below. |

- `stream: false` → single WAV/PCM body at the engine's native rate.
- `stream: true` → `text/event-stream` frames
  `data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>, "seq": <n>}`
  terminated by `data: [DONE]`; `seq` orders chunks within a turn.
- Gateway sentence/clause splitting over a buffered engine is
  `delivery-chunked`, never `generation-streaming`, and must be declared so.

## Incremental profile: `WS /v1/audio/speech/stream`

Bidirectional text-in/audio-out for engines with native incremental inference:

| Message | Direction | Semantics |
| - | - | - |
| `session.update` | client → server | Voice, language, namespaced extensions. |
| `input_text.append` | client → server | Appends text; may emit audio deltas before `flush`. |
| `input_text.flush` | client → server | End-of-input: generate trailing audio for buffered text. |
| audio delta | server → client | Ordered `SynthesisChunk` (`seq`, `final`); same framing as SSE. |
| `cancel` | client → server | One `CancelKind`; server replies with cancel acknowledgement. |
| `session.reuse` | client → server | Starts a new utterance on the kept-alive synthesis context. |

Sessions may be reused across utterances (`session.reuse`); cancellation is
best-effort and acknowledged, never assumed to stop GPU work.

## Voice resources

`POST /v1/voices` (multipart audio upload) mints `clone:<id>`; 400 when
cloning is disabled or the sample is undecodable. **Audio is always native
rate, never transcoded by the adapter**; consumers resample once at the
pipeline boundary.
