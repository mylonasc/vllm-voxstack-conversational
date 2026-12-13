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

The agent reads [`GET /engines`](./http-api#selecting-a-speech-engine) when
listing session choices and when a call connects. The negotiated engine IDs
and exact model IDs are sent on every speech request for that call. If a
deployment changes during a call, it cannot silently fall back to a different
model. With no selectors the agent uses the gateway's defaults; both must
be ready and compatible with this profile.

Set `AGENT_STT_MODEL` or `AGENT_TTS_MODEL` to restrict the choices for a role
to a specific model. An explicit `STT_URL`/`TTS_URL` (Compose:
`AGENT_STT_URL`/`AGENT_TTS_URL`) fixes that role to the operator's endpoint
and disables engine, model, and language selection for it. Leave
`AGENT_TTS_VOICE` blank to use the selected catalog's first voice, or
configure a specific name; a call can override it with a compatible voice.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness, gateway URL, whether the OpenAI key is set |
| `GET` | `/ready` | 200 only when the gateway answers |
| `GET` | `/events?session=<id>` | SSE: turns, partials, tokens, stage states |
| `GET` | `/v1/speech-options` | Ready batch STT and synthesis bindings with applicable languages and voices |
| `GET` | `/v1/voices` | Legacy lookup for the default TTS voice catalog |
| `WS` | `/ws?session=<id>` | 16 kHz PCM16 in/out; closes 1011 without `OPENAI_API_KEY` |

Try it: `./scripts/serve-demos.sh`, open `http://localhost:5173/agent.html`,
select the ready engines and press Talk. The WebSocket accepts `stt_engine`,
`tts_engine`, optional model assertions (`stt_model`, `tts_model`), and
optional `stt_language`, `tts_language`, and `voice`. Unavailable or invalid
choices close the connection before audio is processed (1008; 1013 when
the inventory itself cannot be reached). The agent does not offer live STT
partials or cloning in this profile. `POST /v1/voices` rejects uploads until
clone references can be resolved end to end.
