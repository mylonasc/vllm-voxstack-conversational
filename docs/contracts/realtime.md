# Contract: Realtime sessions — v0.2.0

`WS /v1/realtime`. A socket alone never implies duplex inference; the
`profile` declared in `session.update` selects orchestration.

## Profiles

| Profile | Turn ownership | Overlap | Semantics |
| - | - | - | - |
| `transcription-only` | external | no | Append/commit audio → revisable deltas → done. |
| `turn-based-cascaded` | external | no | Gateway orchestrates STT → LLM → TTS as separate calls. |
| `turn-based-omni` | external | no | One session emits transcript + audio events; gateway manages turns. |
| `native-duplex` | model | yes | Continuous listen/speak; gateway must not impose VAD commits. |
| `continuous-transform` | n/a (reserved) | yes | Turn-free translation/enhancement; implementation deferred. |

## Lifecycle (transcription direction)

`session.created` → `session.update` (`profile`, model, language, namespaced
extensions such as `chunk_ms` or VAD config) →
`input_audio_buffer.append` (base64 PCM16) → `commit` →
`transcription.delta` → `transcription.done`.

TTS generation over the same shape: `response.create` → `audio.delta[]`
(`{audio, sample_rate, seq}`) → `response.done`.

## Delta format

```json
{"type": "transcription.delta", "segment_id": "s3", "revision": 2, "text": "hello world", "is_final": false}
```

A higher `revision` for one `segment_id` replaces its text; `is_final`
marks end-of-turn stability. Clients keep a stable prefix only behind
finality, never behind delta order.

## Interruption (five ops, not one)

| Op | Semantics |
| - | - |
| `clear-input` | Drop uncommitted input. |
| `cancel-generation` | Stop engine generation; acknowledged, best-effort on GPU work. |
| `discard-unplayed` | Drop queued audio not yet played. |
| `truncate-history` | Cut unheard history from conversation context. |
| `reset-session` | Full session reset. |

Unsupported ops are declared in the capability record and rejected with
`unsupported_capability`; some duplex models cannot preserve context after
cancel.

## Stream rules

Ordering via `seq`; `correlation_id` links deltas to their turn; backpressure
is signaled with `engine_overloaded` (429 + depth) instead of silent drops;
`end-of-input` and `end-of-output` are distinct events; terminal errors use
the `errors.md` envelope; sessions are cleaned up server-side on close.
