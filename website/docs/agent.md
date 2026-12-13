---
title: Voice agent (Pipecat)
sidebar_position: 6
---

# Voice agent — the modular conversational system

The `agent` service (port 8103) runs **one Pipecat pipeline per browser
connection**, orchestrating the local engines with a remote LLM:

```
microphone → gateway batch STT → OpenAI LLM → gateway buffered TTS → speaker
```

Only the LLM call leaves the box; STT and TTS stay on the LAN. This is the
full interactive pipeline the [admin dashboard](./architecture#helper-uis)
links to, and the `agent.html` demo drives.

## How a turn flows

1. The browser opens `WS /ws?session=<id>` streaming 16 kHz PCM16 mono, plus
   `GET /events?session=<id>` (SSE) with the same id for observability.
2. A local Silero VAD analyzer (ONNX, CPU) segments speech; each segment is
   transcribed with **one gateway batch call**
   (`POST /v1/audio/transcriptions` on the STT engine).
3. The transcript enters the LLM context; GPT-4o (`OPENAI_MODEL`) replies.
4. Each reply sentence is synthesized with **one gateway TTS call**
   (`POST /v1/audio/speech` on the TTS engine, `AGENT_TTS_VOICE`) and played.
5. A Pipecat observer streams turns, interim transcripts, streamed LLM
   tokens and stage states to `/events`; the demo page renders them as a
   transcript, a live token stream and a pipeline diagram whose stages light
   up (mic → VAD → STT → LLM → TTS → speaker).

## Swappable modules

Each stage is an independent service object, so modules can be replaced
without touching the pipeline wiring (`apps/agent/pipeline.py`,
`apps/agent/services.py`):

| Stage | Default | Swap it with |
| --- | --- | --- |
| STT | `VoxStackSTTService` → gateway batch STT | Any Pipecat `SegmentedSTTService` (e.g. a spike winner wired to a new gateway endpoint) |
| LLM | `OpenAIResponsesLLMService` (`gpt-4o`) | Any Pipecat LLM service; prompt via `AGENT_SYSTEM_PROMPT` |
| TTS | `VoxStackTTSService` → gateway TTS | Any Pipecat `TTSService` (voice via `AGENT_TTS_VOICE`) |
| VAD | Silero ONNX analyzer | Any Pipecat VAD analyzer |
| Transport | `RawPcmSerializer` over FastAPI WebSocket | Any Pipecat transport |

With `AGENT_STT_MODEL` / `AGENT_TTS_MODEL` empty (recommended), the agent
uses the gateway's defaults. In a factory stack these are the planned
bindings; in an unplanned stack, the resident models remain admin-managed.
Leave `AGENT_TTS_VOICE` blank to use the active catalog's first voice, or
configure a specific name. The agent reads [`GET /engines`](./http-api#selecting-a-speech-engine)
when listing voices and starting a session, without changing the configured
voice. A configured voice that's not in the active catalog needs to be
corrected or overridden with a valid per-session voice.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness, gateway URL, whether the OpenAI key is set |
| `GET` | `/ready` | 200 only when the gateway answers |
| `GET` | `/events?session=<id>` | SSE: turns, partials, tokens, stage states |
| `GET` | `/v1/voices` | Active engine's voice catalog, with a configured fallback, plus uploaded clones when enabled |
| `POST` | `/v1/voices` | Upload a clone sample (requires cloning enabled) |
| `WS` | `/ws?session=<id>` | 16 kHz PCM16 in/out; closes 1011 without `OPENAI_API_KEY` |

Try it: `./scripts/serve-demos.sh`, open
`http://localhost:5173/agent.html`, press Talk. The agent demo has a voice dropdown (fallback: `AGENT_TTS_VOICES`, comma-separated)
sent per connection as `/ws?voice=…`, so tabs do not interfere. Unknown names
are rejected with code 1008 before any audio flows. With
`AGENT_VOICE_CLONING=true` (cloning-capable engines only) the demo also
offers recording a sample, uploaded to `POST /v1/voices` and selectable as
`clone:<id>` (`GET /v1/voices` lists catalog + clones).
