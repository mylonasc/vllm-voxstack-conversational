# EPIC: Engine interface unification (transcribe / synthesize / realtime)

**Status:** accepted · **Delivery:** slices `EIFN-01`…`EIFN-09`, tracked in
[parent issue #27](https://github.com/mylonasc/vllm-voxstack-conversational/issues/27) · **Evidence:** spikes 001–007 (`spikes/`)

**Scope (narrow):** the *engine edge* — the boundary between the agent/gateway
and a model container. The goal is that any STT or TTS engine becomes
interchangeable behind one client interface, with the same request shapes,
capability discovery and error taxonomy, so that adding a model means adding an
adapter — never editing the gateway.

## 1. Scope

| Concern | In this epic? | Where it lives |
| - | - | - |
| Transcribe / synthesize / realtime contracts | **yes** | §4 |
| Capability record + error contract | **yes** | §4.4, §4.5 |
| Adapter protocol changes (`warm`, `cancel`, capabilities, `extras`) | **yes** | §6 |
| Adapter conformance harness + perf budget | **yes** | §8 (`EIFN-03`) |
| Capability-based routing in agent/gateway | **yes** | §8 (`EIFN-08`) |
| Client↔agent edge (RTVI) | no | `docs/notes/deferred-interfaces.md` §1 |
| Model↔model context (RCS) | no | `docs/notes/deferred-interfaces.md` §2 |
| Fused LLM+STT and end-to-end speech models | no | `docs/notes/deferred-interfaces.md` §3 |
| Generating compose from manifests | no | `docs/notes/deferred-interfaces.md` §4 |

Unification is about the **wire interface, lifecycle and error handling** — not
about weights, runtimes or licenses. A GGUF on CPU and a BF16 checkpoint on
vLLM will never look the same operationally, and the contract does not try to
make them. The rule that keeps this honest: unify *transport and lifecycle*,
never *features*. Engine-specific capability (Nemotron's `chunk_ms`,
Qwen3-ASR's hotwords, Pocket's `hf://` voices, Libra's styles) travels through a
declared escape hatch, so the best engine is never capped at the worst engine's
feature set.

## 2. Why: the failure modes this fixes

Every item below was observed, not hypothesized.

| Observed | Contract consequence |
| - | - |
| Voice `Chelsie` → bare 400, empty body, agent silently mute | Voices are a **declared catalog** from the capability record; unknown voice → typed `invalid_voice` before the engine is called |
| Voxtral ignores `language` entirely (identical output for `el`, `en`, none) | Declared language coverage; adapter reports *ignored*, never pretends |
| Greek on Voxtral fails without error (transliteration, 101.78 % WER) | Language support is a correctness property; conformance includes an unsupported-language probe |
| Nemotron keeps generate state on the model object; concurrent calls corrupt/hang | **Concurrency class** is part of the capability record, and dictates replica scaling |
| Libra CUDA graphs and Pocket are not thread-safe either | Same: lock + replicas, never threads |
| Nemotron's published GGUF is unloadable against the shipped runtime | Models are addressed as `(repo, revision, quant)` and validated against the exact runtime |
| Cohere needs its own vLLM image, not the stack's Omni base | Contract is runtime-agnostic; serving image is a per-family detail |
| Cold start: JIT + weights + load = 20 s–2 min | `warm()` gates `/ready`; `/ready` without warmup is a lie |
| Error bodies swallowed at every hop until PR #21 | Uniform error contract, logged with model + status |

## 3. Per-model nuances (evidence base)

### Qwen3-TTS (vLLM-Omni; incumbent, spike 001)

- Fixed CustomVoice speaker set. Unknown names fail with a bare 400 and an
  empty explanatory body — this exact failure mode took down the voice agent
  until the agent pinned a verified voice (PR #22).
- Two transports, one endpoint: buffered WAV vs. SSE (`stream: true`) with
  vLLM-Omni-specific base64-PCM frames. Not standard OpenAI SSE; our harness
  and adapter parse the Omni framing explicitly.
- TTFA ≈ E2E when buffered (~736 ms); ~15–27 ms with SSE. Same audio either way.

### Voxtral realtime (incumbent STT, spike 002)

- Speaks an OpenAI-Realtime-style WebSocket protocol
  (`session.update` → `input_audio_buffer.append/commit` →
  `transcription.delta/done`), which is why the gateway's batch endpoint
  streams files through the *realtime* path.
- Ignores the `language` field: explicit `el`, `en` and omitted all returned
  byte-identical output (verified).
- Greek is unsupported and fails *without error* (transliteration garbage,
  101.78 % WER).

### Cohere Transcribe 2.0 (spike 002)

- Batch-only: no streaming mode exists. Served by a dedicated vLLM image
  (`vLLM-openai:cohere-asr-v2`), *not* the stack's vLLM-Omni base.
- `verbose_json` + `timestamp_granularities[]=word` works out of the box.
- Explicit `language` recommended on short clips (vendor guidance, confirmed).
- GGUF Q8_0 was transcript-identical to BF16 on 42 clips: quantization can be
  free, but only a parity run proves it.

### Granite TurboCTC (spike 004)

- Transformers-only (`AutoModelForCTC`, greedy, deterministic: CPU and GPU
  transcripts identical). No upstream server exists; the spike defines one.
- Streaming is DIY: block-chunked prefix decoding gives first partials in
  ~8 ms on GPU, but partial *stability* across chunks is unevaluated.
- No word timestamps from this path (needs `audio.cpp`); the contract must
  allow backends to omit timestamp support honestly.

### Qwen3-ASR 1.7B / 0.6B (spike 005)

- Transformers AR decode; weights unify streaming and offline inference, but
  only the batch path was measured. The contract must not claim the streaming
  mode until it is measured (see §4.3).
- Hotwords/context prompting (`prompt` field) demonstrably rescues proper
  nouns (70 % → ~30 % WER on the targeted clip).
- The 0.6B model loads in the stack's *existing* vLLM-Omni image with no new
  serving code — the cheapest integration of any candidate. Runtime
  compatibility is per-(model, image) and must be recorded, not assumed.
- A sibling forced-aligner model exists for word timestamps: timestamping can
  be a *separate* capability backed by a *separate* model.

### Nemotron streaming 0.6B (spike 007)

- True cache-aware streaming with an inference-time knob
  (`chunk_ms` ∈ {80, 160, 560, 1120} → lookahead tokens): first partial in
  ~19–24 ms GPU / 75 ms CPU at every setting; throughput scales 8→43× RTF.
- The Transformers streaming path keeps generate state on the model object:
  concurrent requests corrupt or hang it. The spike server serializes with a
  lock. Thread-safety is a per-backend property the contract must declare,
  because it dictates deploy topology.
- The only published GGUF is unloadable (missing `joint.out.bias` vs the
  available runtime build): quant artifacts must be validated against the
  exact runtime, never assumed compatible.
- English-only; NVIDIA Open Model License (commercially usable per the card,
  not OSI) — license travels with the capability record.

### Libra-TTS (spike 003)

- Ships as a Python library (CUDA graphs / ONNX), no server; the spike defines
  a minimal OpenAI-compatible SSE endpoint around it.
- CUDA graphs are not thread-safe under concurrent `synthesize()` calls
  (`compile=False` does not help); same locked-worker conclusion as Nemotron.
- Batch synthesis: TTFA ≈ E2E (~744 ms CUDA, ~7.3 s ONNX). The SSE frames are
  delivery chunking, not in-talker streaming — the contract must distinguish
  the two, because only the latter lowers time-to-first-audio below synthesis
  latency.
- Fixed 8 voices + 12 styles; no cloning.

### Pocket TTS (spike 006)

- Python library plus demo UI, no OpenAI-compatible server; true
  token-streaming (`generate_audio_stream`, TTFA 81 ms CPU / 19 ms GPU).
- Not thread-safe upstream either; CPU-first by design (GPU path needed a
  host-side `.cpu()` fix in our server).
- Pre-made voices **plus audio-prompt cloning** (`hf://` or local wav).
  Cloning has no OpenAI field — carried as `POST /v1/voices` upload +
  `clone:<id>` reference.
- Gated weights with a prohibited-use clause: license gates belong in the
  capability record, surfaced in the admin UI before download, not after.

### Cross-cutting lessons

- **Voice identity is an unvalidated string everywhere** → declare catalogs,
  validate before dispatch.
- **Language support fails silently** on at least two engines → declared
  coverage + negative conformance probe.
- **Cold starts dominate first impressions** → liveness ≠ readiness, and
  readiness means warm.
- **Quantization is a (weights, runtime) pair**, validated by parity runs.
- **Error bodies get swallowed** unless the contract makes them structured.

## 4. Contracts

Three endpoint families. OpenAI shapes are adopted where they fit; everything
else is explicit precisely where OpenAI is silent.

### 4.1 Transcribe (batch/offline STT)

`POST /v1/audio/transcriptions`, multipart (`file`, `model`, `language?`,
`prompt?` for hotwords, `response_format: json|verbose_json`).

Response: `{"text", "language"?, "duration"?, "words"?[]}` with word
timestamps only when the backend supports them.

Stateless and cacheable; streaming knobs stay out of it. This shape already
absorbed Cohere, Granite, Qwen3-ASR and Nemotron-offline with zero friction,
and Pipecat's `OpenAISTTService` speaks it natively. Optional `perception`
(tone, speech rate) is reserved for a future RCS adapter and is *not* folded
into `text`.

### 4.2 Synthesize (TTS, buffered + streaming)

`POST /v1/audio/speech`, JSON (`model`, `input`, `voice`, `language?`,
`style?`, `response_format`, `stream: true|false`).

- `stream: false` → single WAV/PCM body.
- `stream: true` → `text/event-stream` frames
  `data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>}` terminated by
  `data: [DONE]`. This pins down the vLLM-Omni-style framing our spikes
  already parse, so chunk counting and TTFA have one definition.
- `voice` is a catalog name from the capability record. Cloned voices use the
  `clone:<id>` form minted by `POST /v1/voices` (multipart audio upload; 400
  when cloning is disabled or the sample is undecodable).
- **Audio is always native rate, never transcoded by the adapter.** Consumers
  resample once, at the pipeline boundary.

### 4.3 Realtime (streaming, both directions)

OpenAI-Realtime-shaped WebSocket sessions, the only widely-read spec designed
for full-duplex speech:

- `session.created` → `session.update` (model, language, plus *namespaced*
  extensions such as `chunk_ms` or VAD config) →
  `input_audio_buffer.append` (base64 PCM16) → `commit` →
  `transcription.delta` partials → `transcription.done`, with
  `input_audio_buffer.clear` for barge-in.
- TTS generation over the same shape: `response.create` → `audio.delta[]` →
  `response.done`. A future end-to-end model reuses the session rather than
  needing a new protocol (deferred, see notes §3).
- Capability record must state whether partials are native or emulated, and
  whether `clear` actually aborts engine work or only the read loop.

### 4.4 Capability record (the part OpenAI doesn't give you)

Every model server serves `GET /v1/models` entries extended with:

```json
{
  "id": "org/model",
  "task": ["transcribe-batch", "transcribe-streaming"],
  "streaming": "native",
  "partials": "native",
  "timestamps": "word",
  "hotwords": true,
  "chunk_ms_options": [80, 160, 560, 1120],
  "voices": ["ryan", "vivian"],
  "voice_cloning": false,
  "voice_ref_kinds": ["name"],
  "languages": ["en", "de"],
  "concurrency": "shared-server",
  "queue_depth": 16,
  "deliveries": [],
  "license": "apache-2.0",
  "extras": ["chunk_ms"]
}
```

`streaming` is `native` | `chunked-delivery` | `false` — conflating the last
two is how a buffered engine reports 20 ms TTFA and then stalls a barge-in.
`extras` declares which engine-specific request fields are accepted.

### 4.5 Error contract

HTTP status + JSON `{"message", "code", "retryable"}` with a closed code set:
`invalid_voice`, `unsupported_language`, `unsupported_capability`,
`audio_too_long`, `bad_audio`, `engine_loading`, `engine_overloaded`,
`upstream_timeout`, `internal`.

`engine_loading` → 503 + `Retry-After`; `engine_overloaded` → 429 + queue
depth. Every error is logged with model + status + code. This is the cheapest
high-value item in the epic: it converts the `Chelsie` class of outage from a
silent failure into a signal the agent can act on.

## 5. Adapter risks

These are the reasons a naive uniform interface underperforms. Each maps to a
concrete decision; none require a redesign of §4.

| Risk | Decision |
| - | - |
| Fake streaming inflates perceived performance | Tri-state `streaming`; measure TTFA per adapter, never per family |
| Emulated STT streaming changes semantics (+0.3–0.9 s endpointing, no partials) | `partials: native\|none`; emulation lives in the pipeline, explicitly |
| A sync engine call inside `async def` blocks the event loop for every session | Sync calls go to a thread/process pool; single-lane engines get a lock **and** a bounded queue |
| Uniform requests cap the best engine at the worst one | `extras` passthrough, validated against `capabilities().extras`; unknown-and-undeclared → `422 unsupported_capability` |
| `/ready` before warmup lies; first user pays JIT/CUDA-graph capture | `warm()` runs one dummy inference; readiness is gated on it |
| Three resamples per turn in Python | Adapters emit native rate + explicit `sample_rate`; exactly one polyphase resample at the pipeline edge |
| One `BackendError` cannot drive retry logic | Closed error enum + `retryable`, mapped per adapter |
| Capability flags as loose attributes drift from reality | `capabilities()` record; conformance asserts *declared == observed* |
| Per-request interface makes cross-user batching impossible | Declare `concurrency` + `queue_depth`; scale single-lane engines by replicas |
| "The abstraction is slow" with no evidence | Adapter overhead budget measured in the harness: `p50 < 20 ms`, `p99 < 75 ms` over direct-engine latency (calibrated on `EIFN-04`/`EIFN-05`) |

## 6. Required changes to the adapter protocol

Current state (`app/adapters/stt.py`, `tts.py`) is close but lacks the hooks
above. Additions, intentionally small:

- `capabilities() -> CapabilityRecord` replacing loose attributes
  (`supports_streaming`, `voices`, …).
- `await warm() -> None` — idempotent, runs one canonical inference.
- `cancel()` on both backends, with documented *best effort* semantics:
  clients must not assume GPU work stops.
- `extras: Mapping[str, Any] | None` on `transcribe()` / `synthesize()`.
- `partials: "native" | "none"` on `STTBackend`; `streaming` tri-state on
  `TTSBackend`.
- `BackendError(code, retryable, upstream_status?)` instead of a bare message.

Everything else stays: `STTStreamSession.append_audio` already takes
arbitrary chunking and PCM16-mono, and `SynthesisChunk` already carries the
sample rate and `final`.

## 7. Decoupling: what Pipecat sees

Pipecat already unifies the client side (frame pipeline, base service classes,
interruption handling, runtime settings frames). This epic mirrors that on the
serving side, and the acceptance criterion is:

- **Pipeline code branches on capabilities, never on model ids.**
- Prefer native Pipecat clients where they exist (Pocket `PocketTTSService`,
  Riva/NIM `Nvidia*Service`, stock `OpenAI*Service` with `base_url` override —
  validated per engine, since strict voices and SSE dialects vary).
- Where they don't exist (Voxtral realtime, Cohere, Granite, Libra), our thin
  clients speak exactly the contracts above.

## 8. Delivery slices

Tracked under the parent issue [#27](https://github.com/mylonasc/vllm-voxstack-conversational/issues/27).

| ID | Issue | Slice | Depends on |
| - | - | - | - |
| `EIFN-01` | [#28](https://github.com/mylonasc/vllm-voxstack-conversational/issues/28) | Freeze contracts, capability record and error taxonomy as versioned specs + conformance checklist | — |
| `EIFN-02` | [#29](https://github.com/mylonasc/vllm-voxstack-conversational/issues/29) | Adapter protocol v2 (§6) with typed errors and a fake engine for tests | `EIFN-01` |
| `EIFN-03` | [#30](https://github.com/mylonasc/vllm-voxstack-conversational/issues/30) | Conformance harness (in-process fake + remote target), fast CI lane, adapter overhead budget | `EIFN-01`, `EIFN-02` |
| `EIFN-04` | [#31](https://github.com/mylonasc/vllm-voxstack-conversational/issues/31) | Reference adapter: Cohere Transcribe (batch STT, word timestamps) | `EIFN-02`, `EIFN-03` |
| `EIFN-05` | [#32](https://github.com/mylonasc/vllm-voxstack-conversational/issues/32) | Reference adapter: Pocket TTS (true streaming, cloning, lock + queue) | `EIFN-02`, `EIFN-03` |
| `EIFN-06` | [#33](https://github.com/mylonasc/vllm-voxstack-conversational/issues/33) | Remaining STT adapters: Granite, Qwen3-ASR, Nemotron, Voxtral | `EIFN-04` |
| `EIFN-07` | [#34](https://github.com/mylonasc/vllm-voxstack-conversational/issues/34) | Remaining TTS adapters: Qwen3-TTS, Libra | `EIFN-05` |
| `EIFN-08` | [#35](https://github.com/mylonasc/vllm-voxstack-conversational/issues/35) | Capability-based routing in agent + gateway (drop model-name branching) | `EIFN-06`, `EIFN-07` |
| `EIFN-09` | [#36](https://github.com/mylonasc/vllm-voxstack-conversational/issues/36) | Nightly certification of real containers; publish results to the admin catalog | `EIFN-03`, `EIFN-06`, `EIFN-07` |

```mermaid
graph LR
  EIFN01[01 contracts] --> EIFN02[02 adapter protocol]
  EIFN01 --> EIFN03[03 conformance]
  EIFN02 --> EIFN03
  EIFN02 --> EIFN04[04 Cohere adapter]
  EIFN02 --> EIFN05[05 Pocket adapter]
  EIFN03 --> EIFN04
  EIFN03 --> EIFN05
  EIFN04 --> EIFN06[06 remaining STT]
  EIFN05 --> EIFN07[07 remaining TTS]
  EIFN06 --> EIFN08[08 capability routing]
  EIFN07 --> EIFN08
  EIFN03 --> EIFN09[09 nightly certification]
  EIFN06 --> EIFN09
  EIFN07 --> EIFN09
```

`EIFN-04` and `EIFN-05` are deliberately the most *different* pair available —
batch/vLLM/word-timestamps versus true-streaming/CPU/cloning/not-thread-safe.
If both fit without a `if model == ...`, the contract is validated; writing all
eight first is how an abstraction gets discovered wrong eight times.

## 9. Definition of done

1. Every engine in the catalog answers `GET /v1/models` with a conformant
   record, and conformance asserts declared == observed.
2. The suite passes in fake mode in CI in under a minute, with no model loads;
   nightly it certifies the real containers.
3. Adapter overhead is inside the §5 budget for both reference adapters.
4. Zero model-name branching outside the adapter registry.
5. Adding an engine is: one adapter class, one registry row, one catalog row.
6. Unsupported voice / language / capability is rejected before the engine is
   called, with a typed, retryable-or-not error.

## 10. Deferred

Out of scope here, kept with their reasoning in
`docs/notes/deferred-interfaces.md`:

- **§1 RTVI** — the client↔agent edge. Revisit when the demo UIs are
  reworked; it is not needed to unify engines.
- **§2 RCS** — model↔model context (perception, expression). Revisit when a
  backend can actually declare deliveries, and only behind an adapter, since
  the standard is alpha.
- **§3 Fused models** — LLM+STT and end-to-end speech. Revisit with a
  forcing-function integration, instrumented against this contract.
- **§4 Generated deployment** — compose from manifests. Revisit after
  `EIFN-08`, when the capability record is the source of truth.
