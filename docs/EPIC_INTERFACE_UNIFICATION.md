# EPIC: Interface unification for TTS/STT backends

**Status:** proposal · **Goal:** one uniform serving contract per task
(batch transcribe, realtime, synthesis) so that Pipecat — and the gateway,
admin UI, and demo clients — branch on *capabilities*, never on model names.

This document distills what seven benchmark spikes (001–007) taught us about
real models, proposes concrete interface shapes, and records where the proposal
is deliberately incomplete (notably fused LLM/STT models such as Gemma 4 E2B).

## 1. Why unification, why now

Every spike that produced a usable result ended in the same place: a model
behind an OpenAI-*shaped* HTTP endpoint, driven by a thin client. The
differences were never in the happy path — they were in voices that don't
exist (`Chelsie` → bare 400), streaming protocols that only look alike,
thread-unsafe runtimes, and error bodies that got swallowed at every hop.
Unification is not about elegance; it is about turning each of those into a
contract item that is declared, validated, and logged once.

Non-goals: unifying *weights, runtimes or licenses*. A GGUF on CPU and a BF16
checkpoint on vLLM will never look the same operationally. The contract covers
the wire interface plus a capability record; everything behind it stays
heterogeneous by design.

## 2. Nuances encountered, per model

### Qwen3-TTS (vLLM-Omni; incumbent, spike 001)

- Fixed CustomVoice speaker set. Unknown names fail with a bare 400 and an
  empty explanatory body — this exact failure mode took down the voice agent
  until the agent pinned a verified voice (PR #22).
- Two transports, one endpoint: buffered WAV vs. SSE (`stream: true`) with
  vLLM-Omni-specific base64-PCM frames. Not standard OpenAI SSE; our
  harness and adapter parse the Omni framing explicitly.
- TTFA ≈ E2E when buffered (~736 ms); ~15–27 ms with SSE. Same audio either way.

### Voxtral realtime (incumbent STT, spike 002)

- Speaks an OpenAI-Realtime-style WebSocket protocol
  (`session.update` → `input_audio_buffer.append/commit` →
  `transcription.delta/done`), which is why the gateway's batch endpoint
  streams files through the *realtime* path.
- **Ignores the `language` field**: explicit `el`, `en` and omitted all
  returned byte-identical output (verified). A contract must not imply
  features the server silently drops.
- Greek is unsupported and fails *without error* (transliteration garbage,
  101.78% WER). Language coverage is a correctness property, not metadata.

### Cohere Transcribe 2.0 (spike 002)

- Batch-only: no streaming mode exists. Served by a dedicated vLLM image
  (`vLLM-openai:cohere-asr-v2`), *not* the stack's vLLM-Omni base — serving
  images are per-family, another reason the contract must be runtime-agnostic.
- `verbose_json` + `timestamp_granularities[]=word` works out of the box.
- Explicit `language` recommended on short clips (vendor guidance, confirmed).
- GGUF Q8_0 was transcript-identical to BF16 on 42 clips: quantization can
  be free, but only a parity run proves it.

### Granite TurboCTC (spike 004)

- Transformers-only (`AutoModelForCTC`, greedy, deterministic: CPU and GPU
  transcripts identical). No upstream server exists; the spike defines one.
- Streaming is DIY: block-chunked prefix decoding gives first partials in
  ~8 ms on GPU, but partial *stability* across chunks is unevaluated.
- No word timestamps from this path (needs `audio.cpp`); the contract must
  allow backends to omit timestamp support honestly.

### Qwen3-ASR 1.7B / 0.6B (spike 005)

- Transformers AR decode; weights unify streaming and offline inference, but
  only the batch path was measured. A contract must not claim the streaming
  mode until it is measured (see §5).
- Hotwords/context prompting (`prompt` field) demonstrably rescues proper
  nouns (70% → ~30% WER on the targeted clip).
- The 0.6B model loads in the stack's *existing* vLLM-Omni image with no new
  serving code — the cheapest integration of any candidate. Runtime
  compatibility is per-(model, image) and must be recorded, not assumed.
- A sibling forced-aligner model exists for word timestamps: timestamping
  can be a *separate* capability backed by a *separate* model.

### Nemotron streaming 0.6B (spike 007)

- True cache-aware streaming with an inference-time knob
  (`chunk_ms` ∈ {80, 160, 560, 1120} → lookahead tokens): first partial in
  ~19–24 ms GPU / 75 ms CPU at every setting; throughput scales 8→43× RTF.
- The Transformers streaming path keeps generate state **on the model
  object**: concurrent requests corrupt or hang it (observed
  `AttributeError`s, then ReadTimeouts). The spike server serializes with a
  lock. Lesson: thread-safety is a per-backend property the contract must
  declare (`shared-server` vs `locked-worker`), because it dictates the
  deploy topology (replicas, not threads).
- The only published GGUF is unloadable (missing `joint.out.bias` vs the
  available runtime build): quant artifacts must be validated against the
  exact runtime, never assumed compatible.
- English-only; NVIDIA Open Model License (commercially usable per the card,
  not OSI) — license travels with the capability record.

### Libra-TTS (spike 003)

- Ships as a Python library (CUDA graphs / ONNX), no server; the spike
  defines a minimal OpenAI-compatible SSE endpoint around it.
- CUDA graphs are **not thread-safe** under concurrent `synthesize()` calls
  (`compile=False` does not help); same locked-worker conclusion as Nemotron.
- Batch synthesis: TTFA ≈ E2E (~744 ms CUDA, ~7.3 s ONNX). The SSE frames
  are delivery chunking, not in-talker streaming — a contract must
  distinguish the two, because only the latter lowers time-to-first-audio
  below synthesis latency.
- Fixed 8 voices + 12 styles; no cloning.

### Pocket TTS (spike 006)

- Python library plus demo UI, no OpenAI-compatible server; true
  token-streaming (`generate_audio_stream`, TTFA 81 ms CPU / 19 ms GPU).
- NOT thread-safe upstream either; CPU-first by design (GPU path needed a
  host-side `.cpu()` fix in our server).
- Pre-made voices **plus audio-prompt cloning** (`hf://` or local wav).
  Cloning has no OpenAI field — our spike contract carries it as
  `POST /v1/voices` upload + `clone:<id>` reference. Any unified contract
  needs this side channel explicitly, or cloning stays proprietary.
- Gated weights with a prohibited-use clause: license gates belong in the
  capability record, surfaced in the admin UI before download, not after.

### Cross-cutting lessons (all spikes)

- **Voice identity is an unvalidated string everywhere.** The `Chelsie`
  outage is the canonical example: valid request shape, nonexistent voice,
  bare 400. Fixed catalogs must be declared per deployment; free-form voice
  fields must be validated with the engine's actual list.
- **Error bodies were swallowed at every hop** until the gateway/agent
  logging work (PR #21): relay the body, log it with model + status.
- **Cold starts dominate first impressions**: weight downloads, JIT
  compilation (FlashInfer: tens of seconds to minutes), model load
  (~2 s–2 min observed). Liveness ≠ readiness; every engine needs both.
- **Language support fails silently** (transliteration, not errors) on at
  least two engines. The contract should carry supported languages, and
  harnesses should include an unsupported-language probe.
- **Quantization is a (weights, runtime) pair**, validated by parity runs,
  never by file extension alone.

## 3. Suggested interface shapes

Three endpoint families. OpenAI shapes are adopted where they fit; the rest
is explicit precisely where OpenAI is silent.

### 3.1 Transcribe (batch/offline STT)

`POST /v1/audio/transcriptions`, multipart (`file`, `model`,
`language?`, `prompt?` for hotwords, `response_format: json|verbose_json`).
Response: `{"text", "language"?, "duration"?, "words"?[]}` with word
timestamps only when the backend supports them.

Rationale: this shape already absorbed Cohere, Granite, Qwen3-ASR and
Nemotron-offline with zero friction, and Pipecat's `OpenAISTTService`
speaks it natively. Keep it stateless and cacheable; keep streaming knobs
out of it.

### 3.2 Synthesize (TTS, buffered + streaming)

`POST /v1/audio/speech`, JSON
(`model`, `input`, `voice`, `language?`, `style?`, `response_format`,
`stream: true|false`).

- `stream: false` → single WAV/PCM body.
- `stream: true` → `text/event-stream` frames
  `data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>}` terminated
  by `data: [DONE]`. This pins down the vLLM-Omni-style framing our spikes
  already parse, so chunk-counting and TTFA have one definition.
- `voice` is a catalog name from the capability record. Cloned voices use
  the `clone:<id>` form minted by `POST /v1/voices` (multipart audio upload;
  400 when cloning is disabled or the sample is undecodable). There is no
  OpenAI field for this; the side channel is part of the contract.

### 3.3 Realtime (streaming, both directions)

OpenAI-Realtime-shaped WebSocket sessions, because it is the only
widely-read spec designed for full-duplex speech:

- `session.created` → `session.update` (model, language, plus namespaced
  extensions such as `chunk_ms` or VAD config — namespaced so the core
  stays stable) → `input_audio_buffer.append` (base64 PCM16) → `commit` →
  `transcription.delta` partials → `transcription.done`, with
  `input_audio_buffer.clear` for barge-in/interruption.
- TTS generation over the same shape: `response.create` → `audio.delta[]`
  chunks → `response.done`. A future end-to-end model reuses this session
  instead of needing a new protocol (see §5).
- Pipecat's Realtime clients already speak this dialect; with a `base_url`
  override they can point at our engines directly.

### 3.4 Capability discovery (the part OpenAI doesn't give you)

Every model server implements `GET /v1/models` entries extended with:

```json
{
  "id": "org/model",
  "task": ["transcribe-batch" , "transcribe-streaming" ],
  "streaming": true,
  "timestamps": "word" ,
  "hotwords": true,
  "chunk_ms_options": [80, 160, 560, 1120],
  "voices": ["ryan", "vivian"],
  "voice_cloning": false,
  "languages": ["en", "de"],
  "concurrency": "shared-server"
}
```

Plus a uniform error contract: HTTP status + JSON `{"message"}` body, always
logged server-side with model and status. The admin catalog, the agent voice
picker, and the demo UIs all read this record instead of hardcoding lists —
that single change would have prevented the `Chelsie` outage class entirely.

## 4. Decoupling: what Pipecat sees

Pipecat already unifies the *client* side (frame pipeline, base service
classes, interruption handling, runtime settings frames). The proposal
mirrors that on the serving side:

- **Pipecat code branches on capabilities, never on model ids** — as our
  `app/adapters` registry already does. New engines add a contract
  implementation + a registry row; pipelines don't change.
- Where Pipecat ships a native client, prefer it: Pocket TTS and Riva/NIM
  endpoints (native `PocketTTSService`, `Nvidia*Service`), OpenAI-compatible
  endpoints (stock `OpenAI*Service` with `base_url` override — to be
  validated per engine, since strict voice names and SSE dialects vary).
- Where it doesn't (Voxtral realtime today; Qwen3-TTS until pipecat-ai#2126
  lands; Cohere/Granite/Libra indefinitely), our thin clients remain the
  integration, speaking exactly the contracts above.

## 5. Flexibility review: is this enough?

Honest status: the batch transcribe + buffered/streaming TTS shapes are
proven across eight engines. The realtime shape is proven for Voxtral and
for Nemotron-style chunked streaming, but the following are untested and
could force a v2 — this is the review checklist, not a promise:

- partial-result *stability* guarantees (revisions vs. finals across chunks);
- barge-in/interruption latency budgets and the exact `clear` semantics;
- multi-turn audio context (does the session remember, or is each turn
  stateless?);
- voice-cloning inputs beyond our upload-side-channel sketch;
- timestamp granularity promises (10 ms vs. 80 ms heads differ by model).

## 6. The fused-LLM concern (e.g. Gemma 4 E2B and similar)

"Fused" here covers two related futures: (a) a single model that does
STT + agent reasoning (encoder fused to the LLM, e.g. Gemma-class
audio-understanding models), and (b) full end-to-end realtime models
(speech in, speech out, turn-taking internal). Both break the assumption
that transcription, reasoning and synthesis are separable calls, and they
will need more than the contracts above. Deliberately, this epic does **not**
solve them in advance — instead it narrows the future work to concrete
questions:

- If the fused model still exposes an offline transcription entry point
  (à la Qwen3-ASR's `apply_transcription_request` on an omni backbone),
  the transcribe contract covers day one with zero changes; only the
  streaming path needs thought.
- If turn-taking lives inside the model, the realtime contract needs a
  "fused session" mode: the server emits transcript *and* audio events on
  one stream, and the gateway forwards rather than orchestrates. The
  open questions are partial stability, interruption latency, timestamp
  availability, and whether the voice is a parameter at all.
- Hotwords/context become system prompts; voice selection may disappear
  entirely (intrinsic voice) or move server-side.
- Recommendation: attempt the first fused-model integration as the
  forcing function, instrumented against the §5 checklist, and let *that*
  run decide whether the realtime contract gains a fused mode or a
  separate endpoint family. Do not over-generalize now.

## 7. Suggested rollout

1. Freeze the three contracts + capability record + error contract as
   `docs/contracts/` (OpenAPI YAML + per-endpoint conformance checklist).
2. Add a conformance test harness: point it at any container, get a
   pass/fail per contract item. New models enter through this gate, not
   through gateway edits.
3. Migrate the spike servers onto the contracts verbatim (most already do),
   then the gateway and agent to capability-based routing/selection.
4. Keep this document open until the first fused-model attempt (§6) either
   confirms the shapes or forces v2.
