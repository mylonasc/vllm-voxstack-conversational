# Deferred interface concerns

Material split out of `docs/EPIC_INTERFACE_UNIFICATION.md` so that the epic
stays focused on the engine edge (agent ↔ model container). Each section is
self-contained, with the trigger that would bring it back into scope.

They are deliberately **not** tracked as `EIFN-*` slices: none of them makes a
TTS or STT engine interchangeable behind one client interface, which is the
epic's only acceptance criterion.

## 1. The client edge: RTVI is not OpenAI Realtime

**Revisit when:** the demo UIs are reworked, or we want transcripts,
interruption and metrics in the browser without maintaining our own protocol.

**They are different layers and different peers.** OpenAI Realtime is a
*model-side* protocol: a session where audio flows in and audio (plus
transcripts, tool calls, turn events) flows out, terminating at a speech model
or an engine wrapping one. RTVI (Real-Time Voice Interface, 2.4.0 with Pipecat
1.17) is a *client↔agent* protocol: it connects a browser or mobile app to the
Pipecat server and carries UI-facing state — handshake and capabilities, who is
speaking, user/bot transcriptions, LLM and TTS lifecycle, function calls,
interruptions, metrics, audio levels, and (2.4.0) Flows node entry. It says
almost nothing about how a model is invoked; `voice`, `language`,
`response_format` and `chunk_ms` have no place in it.

Stacked, they compose cleanly:

```
browser ──RTVI (+ WebRTC or WS transport)──► agent (Pipecat) ──OpenAI-shaped contracts──► engines
   ▲                                             ▲                                      ▲
   └── chat UI, transcripts, interruptions        └── pipeline, VAD, turn-taking         └── transcribe / synthesize / realtime
```

Consequences worth acting on:

- **Adopt RTVI for the demo UIs.** It is enabled by default in
  `PipelineWorker` (`RTVIProcessor` + `RTVIObserver`), and `@pipecat-ai/*`
  clients exist for browser/mobile. Our hand-rolled `/ws` demo JSON then
  becomes unnecessary: transcript, `bot-output` with word-level
  `spoken_progress`, interruption, metrics and audio levels all arrive as
  standard messages, versioned.
- **RTVI already has our capability-discovery idea at the client edge.**
  `bot-ready` carries `capabilities` (`audio_in`, `audio_out`, `video_in`,
  `screen_in`, `video_out`, `metrics`) since 2.2.0, so the UI can hide
  controls the bot cannot serve — the same principle as the `/v1/models`
  extension, one boundary out.
- **Use its audio fallback, not a custom one.** For transports without a media
  track, RTVI defines `raw-audio` / `raw-audio-batch` client messages:
  base64 PCM16 with explicit `sampleRate` and `numChannels` — materially the
  same payload our WS demo invented, now standardized, and accepting the same
  batching our eval harness uses.
- **Do not let RTVI leak inward.** It is not a serving contract: it carries
  *results* of STT/LLM/TTS, not their requests. A model container must never
  be asked to speak RTVI.
- **RTVI is not the transport limiter, but it isn't a transport.** WebSocket +
  base64 is fine for a LAN demo but adds head-of-line and encoding overhead;
  WebRTC is the production path. RTVI rides either unchanged.

When adopted, two open items: the voice picker moves from a `?voice=` URL
parameter to a `client-message` / runtime settings update, and the demo's audio
path moves to a Pipecat client transport.

## 2. The intra-pipeline edge: RCS

**Revisit when:** a TTS backend can actually declare deliveries/sounds, or an
STT backend can emit perception. Until then there is nothing to carry.

RCS (Real-time Context Standard, 0.1 alpha, implemented in Pipecat 1.15+ and
surfaced to clients over RTVI 2.3+) standardizes what models in the chain pass
*between each other*: perception (tone, speech rate) from STT to LLM inline at
the head of the user's message, and expression (delivery tags, sounds, pauses,
stress) from LLM to TTS inline in the reply text. It exists precisely because a
plain `{"text": "..."}` pipe discards how the user sounded and how the reply
should be said.

If adopted, the changes to the engine contracts are additive:

- **Transcribe gains an optional `perception` object**
  (`[{name, labels|value}]` with declared vocabularies) instead of smuggling
  markup into `text`. A backend with no acoustic classifier omits it.
- **Synthesize treats RCS markup as valid input** and declares which
  deliveries/sounds it performs in its capability record (`deliveries`,
  `sounds`, `pauses`, `emphasis`, `free_text`). Unknown tags are stripped,
  never fatal — the same "declare, validate, do not 400 on prose" rule as
  voices.

Cautions: 0.1 is alpha and explicitly not backward compatible before 1.0, so
the markup must stay behind an adapter and out of stored transcripts and the
public schema; and RCS does not define how declarations reach the models — that
wiring is ours to choose.

## 3. Fused models (e.g. Gemma 4 E2B and similar)

**Revisit when:** we attempt the first fused integration, which should be the
forcing function that decides whether the realtime contract gains a fused mode
or a separate endpoint family.

"Fused" covers two related futures: (a) a single model that does STT + agent
reasoning (encoder fused to the LLM, e.g. Gemma-class audio-understanding
models), and (b) full end-to-end realtime models (speech in, speech out,
turn-taking internal). Both break the assumption that transcription, reasoning
and synthesis are separable calls.

Deliberately unsolved in advance; instead narrowed to concrete questions:

- If the fused model still exposes an offline transcription entry point (à la
  Qwen3-ASR's `apply_transcription_request` on an omni backbone), the
  transcribe contract covers day one unchanged; only streaming needs thought.
- If turn-taking lives inside the model, the realtime contract needs a
  **fused session** mode: the server emits transcript *and* audio events on one
  stream, and the gateway forwards rather than orchestrates. Open questions:
  partial stability, interruption latency, timestamp availability, and whether
  voice is a parameter at all.
- Hotwords/context become system prompts; voice selection may disappear
  entirely (intrinsic voice) or move server-side.

## 4. Generated deployment from manifests

**Revisit when:** `EIFN-08` makes the capability record the source of truth.

Today `deploy/compose.yaml` is hand-maintained and one model per vLLM process
is a manual rule. The natural next step is to generate services from the same
pack manifests used by the registry — per-engine VRAM budgets, concurrency
class, image family, `/health` + `/ready` + `/load` + `/unload` — so that
"add a model" is a manifest edit rather than a compose edit followed by an OOM
discovery. This is packaging convenience, not interface work, which is why it
sits outside the epic.
