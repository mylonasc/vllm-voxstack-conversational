# EPIC: Engine interface unification (transcribe / synthesize / realtime)

**Status:** accepted · **Contract:** v0.2 (realtime-first, runtime-agnostic) ·
**Delivery:** slices `EIFN-01`…`EIFN-10`, tracked in
[parent issue #27](https://github.com/mylonasc/vllm-voxstack-conversational/issues/27) ·
**Evidence:** spikes 001–007 (`spikes/`), review `voxstack_interface_review.md`

**Scope (narrow, realtime-first):** the *engine edge* — the boundary between the
agent/gateway and a model container. Any STT, TTS, audio-reasoning or duplex
engine becomes interchangeable behind one client interface: same request
shapes, typed deltas, capability discovery, interruption and error handling.
Adding a model means adding an adapter plus a serving image — never editing
the gateway. Custom repo-provided services (Dockerfile per family + public
image) are first-class, not an exception to vLLM serving.

**Deltas are typed semantics, not wire.** An STT delta is a revisable partial
hypothesis (segment id + revision + finality); a TTS delta is an ordered audio
chunk (`seq` + `final`). HTTP/SSE, WebSocket, gRPC and in-process servers all
map to the same `TranscriptionDelta` / `SynthesisChunk` types. Adapters
translate engine wire to these types and never expose engine framing upstream.
A vLLM `transcription.delta` and a custom `ThreadingHTTPServer` SSE frame are
equal citizens if they carry the same semantics.

## 1. Scope

| Concern | In this epic? | Where it lives |
| - | - | - |
| Transcribe / synthesize / incremental-TTS / realtime session profiles | **yes** | §4.1, §4.2, §4.3 |
| Multimodal audio-in (`POST /v1/chat/completions`, reserved) | **yes (contract)** | §4.7 |
| Typed deltas, interruption taxonomy, flow control | **yes** | §4.3, §6 |
| Capability record v0.2 + error contract | **yes** | §4.4, §4.5 |
| Adapter protocol v2 (`capabilities`, `warm`, `cancel(kind)`, `extras`, `on_delta`) | **yes** | §6 |
| Custom serving: Dockerfile per family + public image + compose wiring | **yes** | §4.6, §8 (`EIFN-04`, `EIFN-05`, `EIFN-09`) |
| Conformance harness + realtime probes + perf budget | **yes** | §8 (`EIFN-03`) |
| Capability-based routing incl. session profiles and affinity | **yes** | §8 (`EIFN-08`) |
| Client↔agent edge (RTVI) | no | `docs/notes/deferred-interfaces.md` §1 |
| RCS expression (TTS delivery markup) | no | deferred notes §2 (perception is optional in §4.1) |
| Continuous transformation (translation/voice-conversion) | no (reserved profile) | §4.3, deferred notes §3 |
| Manifest-generated deployment | no (images yes, generation no) | deferred notes §4 |

Unification is about **transport, lifecycle and error handling** — not about
weights, runtimes or licenses. A GGUF on CPU and a BF16 checkpoint on vLLM
will never look the same operationally, and the contract does not try to make
them. The rule that keeps this honest: unify *transport and lifecycle*,
never *features*. Engine-specific capability (Nemotron's `chunk_ms`,
Qwen3-ASR's hotwords, Pocket's `hf://` voices, Libra's styles, duplex turn
ownership) travels through a declared escape hatch, so the best engine is
never capped at the worst engine's feature set.

## 2. Why: the failure modes this fixes

Every item below was observed, not hypothesized, plus realtime gaps from the
interface review.

| Observed / gap | Contract consequence |
| - | - |
| Voice `Chelsie` → bare 400, empty body, agent silently mute | Voices are a **declared catalog**; unknown voice → typed `invalid_voice` before the engine is called |
| Voxtral ignores `language` entirely (identical output for `el`, `en`, none) | Declared language coverage; adapter reports *ignored*, never pretends |
| Greek on Voxtral fails without error (101.78 % WER transliteration) | Language support is a correctness property; conformance includes an unsupported-language probe |
| Gateway streams files through the *realtime* socket (`app/batch.py`) | Batch dispatches **natively** to `POST /v1/audio/transcriptions`; realtime replay is forbidden |
| `on_partial(str)` assumes append-only text | Deltas carry `segment_id` + `revision` + `is_final`; revision replaces, stable prefix holds |
| `input_audio_buffer.clear` treated as barge-in | Five distinct cancel ops (`clear-input`, `cancel-generation`, `discard-unplayed`, `truncate-history`, `reset-session`); unsupported ops are declared |
| Nemotron keeps generate state on the model object; concurrent calls corrupt/hang | **Concurrency class** is part of the capability record, and dictates replica scaling |
| Libra CUDA graphs and Pocket are not thread-safe either | Same: lock + bounded queue + `429 engine_overloaded`, never threads |
| Nemotron's published GGUF is unloadable against the shipped runtime | Models are addressed as `(repo, revision, quant, image)` and validated against the exact runtime |
| Cohere needs its own vLLM image, not the stack's Omni base | Contract is runtime-agnostic; custom Dockerfile + public image is the normal case (§4.6) |
| Cold start: JIT + weights + load = 20 s–2 min | `warm()` gates `/ready`; `/ready` without warmup is a lie |
| Error bodies swallowed at every hop until PR #21 | Uniform error contract, logged with model + status + code |
| Sentence-splitting reported as streaming TTFA | `generation-streaming` vs `delivery-chunked` vs `buffered` are distinct; only native incremental lowers time-to-first-audio |
| Duplex engine fights external VAD/interruption | Session profile declares `turn_ownership: external\|model\|continuous`; model-owned turns bypass gateway endpointing |

## 3. Per-model nuances (evidence base)

Spikes 001–007 stand. The review adds validation targets below, prioritized by
the **contract semantics they exercise** — P0 means validate before freeze,
not productionize every checkpoint. Verify checkpoint licenses and runtime
support per model when integrating (gated weights, prohibited-use clauses and
non-OSI research licenses appear in this list).

### Incumbents and spike coverage (unchanged)

Qwen3-TTS CustomVoice (spike 001), Voxtral realtime (002), Cohere Transcribe
2.0 (002), Granite TurboCTC (004), Qwen3-ASR 1.7B/0.6B (005), Nemotron
streaming 0.6B (007), Libra-TTS (003), Pocket TTS (006). See previous revision
for per-model notes; cross-cutting lessons (declared voices, declared
languages, warm readiness, `(weights, runtime)` parity, structured errors)
still apply.

### P0 validation set (new; blocks §4 freeze)

- **Incremental TTS + voice conditioning:** CosyVoice3, VibeVoice-Realtime,
  Kyutai TTS (delayed-streams). Exercises `WS /v1/audio/speech/stream`
  (`append`/`flush`/`cancel`/reuse), persistent synthesis context, native
  incremental vs gateway sentence-splitting, session reuse. Retest Qwen3-TTS
  CustomVoice under incremental serving (VoxServe/vLLM-Omni); isolated TTFA
  does not measure LLM→TTS overlap.
- **Richer voice conditioning:** Qwen3-TTS Base / VoiceDesign — reference
  audio, reference audio + transcript, cached conditioning, natural-language
  design. Wire stays `voice: string`; internally a discriminated `VoiceRef`
  (`name|clone|audio|audio+transcript|cached|text|intrinsic`).
- **Audio-native reasoning + turn-based fusion:** Gemma 4 E2B, Qwen3-Omni.
  Exercises reserved `POST /v1/chat/completions` audio-in with external TTS,
  optionally parallel ASR for UI transcripts. Turn-based omni reuses one
  session for transcript + audio events with externally managed turns.
- **Native full duplex:** MiniCPM-o 4.5 plus PersonaPlex or Moshi. Exercises
  model-owned turn-taking, concurrent input/output, overlap, silence handling,
  model-specific interruption and context-after-cancel semantics. Gateway must
  not impose VAD commits on these profiles.
- **Rich ASR + perception:** VibeVoice-ASR, faster-whisper (baseline), plus
  SenseVoice for acoustic events / expressive characteristics. Exercises native
  batch, structured segments (id/start/end/speaker/channel/language/finality),
  optional words/confidences, time-aligned acoustic observations, revision
  semantics. Diarization stays distinct from identity; inferred emotions are
  uncertain observations.

### P1 (optional profiles; after freeze)

Kyutai STT, Moonshine, Sherpa-ONNX (streaming architectures, CPU/edge,
non-PyTorch runtimes); Hibiki (continuous translation, reserved profile);
Fish Speech S2 Pro, Chatterbox (expressive synthesis, extra conditioning).

### P2 (fleet diversity; on demand)

Kokoro, Piper (lightweight non-LLM TTS, CPU-first).

## 4. Contracts

Five endpoint families. OpenAI shapes are adopted where they fit; everything
else is explicit precisely where OpenAI is silent. Custom servers implement
the same semantics over their own transport — identical wire is not required.

### 4.1 Transcribe (batch/offline STT, native)

`POST /v1/audio/transcriptions`, multipart (`file`, `model`, `language?`,
`prompt?` for hotwords, `response_format: json|verbose_json`). **Native
dispatch**: batch never replays through a realtime socket. Optional
progressive mode: same endpoint with `Accept: text/event-stream` emitting
`TranscriptionDelta` frames, then a final `TranscriptionResult`.

Response: `{"text", "language"?, "duration"?, "segments"?[], "words"?[]}`.
Segments carry `id/start/end/speaker/channel/language/text/is_final`; words
and confidences are optional. Optional `perception` (tone, speech rate as
`[{name, labels|value}]` with declared vocabularies) rides alongside `text`
and is never folded into it. Backends without classifiers omit it.

### 4.2 Synthesize (complete-text + incremental)

`POST /v1/audio/speech`, JSON (`model`, `input`, `voice`, `language?`,
`style?`, `response_format`, `stream: true|false`).

- `stream: false` → single WAV/PCM body.
- `stream: true` → `text/event-stream` frames
  `data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>, "seq": <n>}`
  terminated by `data: [DONE]` (vLLM-Omni-style framing already parsed by our
  spikes; `seq` is new and required).
- **Incremental profile:** `WS /v1/audio/speech/stream` — bidirectional
  text-in/audio-out: `append_text` → audio `SynthesisChunk` deltas →
  `flush` (end-of-input) → trailing deltas → `done`. Supports `cancel(kind)`
  and session reuse across utterances. Gateway sentence/clause splitting is
  `delivery-chunked`, never `generation-streaming`.
- `voice` is a catalog name, `clone:<id>` reference (`POST /v1/voices`
  upload; 400 when disabled/undecodable), or any declared `VoiceRef` kind.
  Unknown voices are rejected before dispatch with typed errors.
- **Audio is always native rate, never transcoded by the adapter.** Consumers
  resample once, at the pipeline boundary.

### 4.3 Realtime (session profiles, both directions)

`WS /v1/realtime` with explicit session profiles — a socket alone never
implies duplex inference:

| Profile | Turns | Overlap | Notes |
| - | - | - | - |
| `transcription-only` | external | no | append/commit → revisable deltas → done |
| `turn-based-cascaded` | external | no | STT → LLM → TTS orchestrated by gateway |
| `turn-based-omni` | external | no | one session emits transcript + audio events |
| `native-duplex` | model | yes | continuous listen/speak; no VAD commits imposed |
| `continuous-transform` | n/a (reserved) | yes | translation/enhancement; no conversational turns |

Common lifecycle: `session.created` → `session.update` (model, language, plus
*namespaced* extensions such as `chunk_ms` or VAD config) →
`input_audio_buffer.append` (base64 PCM16) → `commit` →
`transcription.delta` (revisable: `segment_id`/`revision`/`is_final`) →
`transcription.done`. Interruption is five ops, not one:

| Op | Meaning |
| - | - |
| `clear-input` | drop uncommitted input |
| `cancel-generation` | stop engine generation |
| `discard-unplayed` | drop queued audio not yet played |
| `truncate-history` | cut unheard history from context |
| `reset-session` | full session reset |

Streams specify ordering (`seq`), correlation IDs, flow control/backpressure,
end-of-input vs end-of-output, cancel acknowledgement, terminal errors and
session cleanup. Capability record states which ops exist and whether cancel
preserves context (some duplex models cannot).

### 4.4 Capability record v0.2 (the part OpenAI doesn't give you)

`GET /v1/models` entries carry a versioned, deployment-specific profile.
Four provenance levels stay distinct: model (weights), runtime (server
image), deployment (enabled here), verified (conformance observed).

```json
{
  "id": "org/model",
  "version": "0.2",
  "tasks": ["transcribe-streaming", "synthesize"],
  "input_streaming": "incremental",
  "output_streaming": "generation-streaming",
  "partials": "revised",
  "turn_ownership": "model",
  "overlap": true,
  "timestamps": "segment",
  "languages": ["en", "de"],
  "voices": ["ryan", "vivian"],
  "voice_cloning": true,
  "voice_ref_kinds": ["name", "audio", "clone", "cached"],
  "concurrency": "single-lane",
  "queue_depth": 4,
  "session_affinity": true,
  "transports": ["websocket"],
  "license": "apache-2.0",
  "extras": ["chunk_ms"],
  "provenance": {"model": "qwen3-tts-0.6b", "runtime": "vllm-omni:v0.34.0", "deployment": "voxstack-tts:12", "verified": "eifn-09/2026-12-10"}
}
```

`input_streaming`: `complete|segmented|incremental`. `output_streaming`:
`buffered|delivery-chunked|generation-streaming`. `partials`:
`native|revised|none` (`revised` = replace-by-id; `native` without ids is a
conformance failure). `extras` declares accepted engine-specific fields.

### 4.5 Error contract

HTTP status + JSON `{"message", "code", "retryable"}` with a closed code set:
`invalid_voice`, `unsupported_language`, `unsupported_capability`,
`audio_too_long`, `bad_audio`, `engine_loading`, `engine_overloaded`,
`upstream_timeout`, `internal`. OpenAI-compatible envelope preserved where
applicable. `engine_loading` → 503 + `Retry-After`; `engine_overloaded` →
429 + queue depth. Every error is logged with model + status + code.

### 4.6 Custom serving (Dockerfile per family + public image)

vLLM is one runtime among many. Each engine family ships
`engines/<family>/Dockerfile` plus a versioned public image; compose
references images, not build logic:

- Minimum server surface: `GET /health`, `GET /ready` (gated on `warm()`),
  `GET /v1/models` (v0.2 record), plus one §4.1–§4.3 profile.
- Transports may differ (HTTP/SSE, WS, gRPC such as Riva, in-process) as
  long as the adapter maps them to the §6 typed interface.
- Single-lane engines (Nemotron, Libra, Pocket) ship lock + bounded queue;
  scale by replicas with `session_affinity`, never threads.
- `(repo, revision, quant, image)` recorded per engine; unloadable pairings
  (e.g. Nemotron GGUF vs runtime build) are rejected at build, not at call.
- Conformance (`EIFN-03` remote lane) runs the same suite against any image
  with only a URL change.

**Standard shape: the harness (`engines/harness/`, EIFN-10).** Custom
servers are FastAPI apps built on one shared module instead of six bespoke
stdlib servers: `GET /health`, warm-gated `GET /ready`, `GET /v1/models`
(from per-engine `capability.json`, schema-validated), typed error envelope,
lock + bounded queue with 429 + depth, upload size limits, API-key auth,
request-id access logs, graceful shutdown. Sync inference (including sync
generators) runs off the event loop; token streaming keeps its TTFA by
bridging piece-by-piece, never collect-then-send.

**One front door (gateway `/engines/*`).** The gateway proxies
`/{family}/{path}` to the configured engine (host URLs from
`ENGINE_BASE_URLS`, defaulting to `engines/ports.py` host ports), streaming
bodies through, with typed errors and the gateway API key. Direct engine
host ports are a dev convenience (`deploy/compose.dev.yaml`); the proxy is
the path that needs no per-engine host bindings at all. Engine request
bodies are size-capped; engine auth stays a follow-up (trusted network).

**Device policy (single shared GPU: RTX 4090 24 GB).** vLLM is GPU-only, so
device choice lives at the image level, selected by environment, not by code:

- Transformers servers (Granite, Qwen3-ASR, Nemotron) ship one CUDA-capable
  image each (`engines/<family>/Dockerfile`, torch CUDA build with CPU
  fallback) and pick device via `DEVICE=cuda|cpu` (`float32` with `cpu`).
- Libra picks `LIBRA_BACKEND=cuda|onnx`; Pocket and faster-whisper are
  CPU-first with an opt-in CUDA path.
- The compose base runs exactly the two sized vLLM services (0.60 / 0.18 GPU
  utilization, one model per process). On-demand GPU servers (Nemotron,
  Qwen3-ASR, Granite-cuda, Libra-cuda, Cohere swap-in) start per task with
  `--gpus` and stop after — never alongside both vLLM services on 24 GB.
- The nightly (`EIFN-09`) certifies engines strictly sequentially for the
  same reason. Device per engine is recorded in `engines/README.md`.

### 4.7 Multimodal audio-in (reserved contract)

`POST /v1/chat/completions` accepts audio input parts alongside text for
Gemma/Qwen3-Omni-class reasoning with external TTS. Optionally the gateway
runs ASR in parallel for UI transcripts with explicit ownership (reasoning
model owns the turn; ASR is display-only). Full omni output (audio + text
from one model) reuses the `turn-based-omni` session, not a new family.

## 5. Adapter risks

| Risk | Decision |
| - | - |
| Fake streaming inflates perceived performance | `generation-streaming` vs `delivery-chunked` vs `buffered`; TTFA per adapter, never per family; incremental retest required |
| Emulated STT streaming changes semantics (+0.3–0.9 s endpointing, no partials) | `partials: native\|revised\|none`; emulation lives in the pipeline, explicitly |
| Append-only partials corrupt revision | Deltas carry `segment_id`/`revision`/`is_final`; conformance asserts replace + stable-prefix behavior |
| `clear` confused with barge-in | Five cancel ops; unsupported ops declared; cancel-ack + stale-audio probes |
| Model-owned turns fight gateway VAD | `turn_ownership` + `overlap`; duplex profiles bypass external endpointing/interruption |
| A sync engine call inside `async def` blocks the event loop for every session | Sync calls go to a thread/process pool; single-lane engines get a lock **and** a bounded queue |
| Uniform requests cap the best engine at the worst one | `extras` passthrough, validated against `capabilities().extras`; unknown-and-undeclared → `422 unsupported_capability` |
| `/ready` before warmup lies; first user pays JIT/CUDA-graph capture | `warm()` runs one dummy inference; readiness is gated on it |
| Three resamples per turn in Python | Adapters emit native rate + explicit `sample_rate`; exactly one polyphase resample at the pipeline edge |
| One `BackendError` cannot drive retry logic | Closed error enum + `retryable` (`BackendError(code, retryable, upstream_status?)`), mapped per adapter |
| Capability flags as loose attributes drift from reality | `CapabilityRecord` v0.2 with provenance; conformance asserts *declared == observed* |
| Custom images drift from the contract | Same suite (`EIFN-03`) against every image; `(repo, revision, quant, image)` recorded; unloadable pairings rejected at build |
| Per-request interface makes cross-user batching impossible | Declare `concurrency` + `queue_depth` + `session_affinity`; scale single-lane engines by replicas |
| "The abstraction is slow" with no evidence | Adapter overhead budget: `p50 < 20 ms`, `p99 < 75 ms` over direct-engine latency (calibrated on `EIFN-04`/`EIFN-05`) |

## 6. Required changes to the adapter protocol

Implemented incrementally; `EIFN-02` freezes v0.2. Landed so far
(`app/adapters/base.py`, `stt.py`, `tts.py`): `TranscriptionDelta`,
`Segment`, `VoiceRef`, `CapabilityRecord` (+`to_dict`), `CancelKind`,
`BackendError(code, retryable, upstream_status?)` with message-only backward
compat, `SynthesisChunk.seq`, `STTStreamSession.cancel(kind)`,
`open_stream(..., on_delta, extras)`, `TTSIncrementalSession`
(`append_text`/`flush`/`audio_deltas`/`cancel`) and
`open_incremental(...)`, `capabilities()` + `warm()` on concrete backends,
`extras` on `transcribe()`/`synthesize()` (Libra `style` via extras).

Still to freeze in `EIFN-02`:

- `capabilities() -> CapabilityRecord` on every backend (replacing loose
  attributes entirely, incl. registry `BackendInfo` migration).
- `partials: "native" | "revised" | "none"`; `input_streaming` /
  `output_streaming` replacing the ryn `supports_streaming` bool.
- Segment revision application helper shared by gateway and Pipecat clients
  (replace-by-id, stable prefix, finality gate).
- `VoiceRef` resolution (`clone:<id>` mint/lookup, cached conditioning
  lifetime) behind `POST /v1/voices`; consent/deletion deferred.

## 7. Decoupling: what Pipecat sees

- **Pipeline code branches on capabilities and session profiles, never on
  model ids.** Profiles select orchestration: gateway-orchestrated
  (`transcription-only`, `turn-based-cascaded`) vs engine-session
  (`turn-based-omni`, `native-duplex` consumed whole).
- Prefer native Pipecat clients where they exist (Pocket `PocketTTSService`,
  Riva/NIM `Nvidia*Service`, stock `OpenAI*Service` with `base_url`
  override — validated per engine, since strict voices and SSE dialects
  vary). Thin clients otherwise, speaking exactly §4.
- Parallel ASR (fast display + accurate final) allowed with explicit
  ownership: exactly one transcript owns the turn.

## 8. Delivery slices

Tracked under the parent issue [#27](https://github.com/mylonasc/vllm-voxstack-conversational/issues/27).

| ID | Issue | Slice | Depends on |
| - | - | - | - |
| `EIFN-01` | [#28](https://github.com/mylonasc/vllm-voxstack-conversational/issues/28) | Freeze contracts v0.2 (profiles, deltas, v0.2 record, error taxonomy) + P0 validation plan + conformance checklist | — |
| `EIFN-02` | [#29](https://github.com/mylonasc/vllm-voxstack-conversational/issues/29) | Adapter protocol v2 (§6) with typed errors/deltas and a fake engine for tests | `EIFN-01` |
| `EIFN-03` | [#30](https://github.com/mylonasc/vllm-voxstack-conversational/issues/30) | Conformance harness (fake + remote image) with realtime probes (revision, cancel, backpressure, overload) + overhead budget | `EIFN-01`, `EIFN-02` |
| `EIFN-04` | [#31](https://github.com/mylonasc/vllm-voxstack-conversational/issues/31) | Reference adapter: Cohere Transcribe (batch STT) + custom-image pattern (`engines/<family>/Dockerfile`) | `EIFN-02`, `EIFN-03` |
| `EIFN-05` | [#32](https://github.com/mylonasc/vllm-voxstack-conversational/issues/32) | Reference adapter: Pocket TTS (true streaming, cloning, lock + queue) + single-lane pattern | `EIFN-02`, `EIFN-03` |
| `EIFN-06` | [#33](https://github.com/mylonasc/vllm-voxstack-conversational/issues/33) | STT + reasoning: Granite, Qwen3-ASR, Nemotron, Voxtral; P0 rich ASR (VibeVoice-ASR, faster-whisper baseline, SenseVoice perception); audio-native validation (Gemma, Qwen3-Omni) | `EIFN-04` |
| `EIFN-07` | [#34](https://github.com/mylonasc/vllm-voxstack-conversational/issues/34) | TTS incremental: Qwen3-TTS (+Base/VoiceDesign, incremental retest), Libra; P0 incremental validation (CosyVoice3, VibeVoice-Realtime, Kyutai TTS) | `EIFN-05` |
| `EIFN-08` | [#35](https://github.com/mylonasc/vllm-voxstack-conversational/issues/35) | Capability/profile routing in agent + gateway (no model-name branching); duplex ownership; per-agent routing + affinity | `EIFN-06`, `EIFN-07` |
| `EIFN-09` | [#36](https://github.com/mylonasc/vllm-voxstack-conversational/issues/36) | Nightly certification of real images (vLLM + custom); publish results to the admin catalog | `EIFN-03`, `EIFN-06`, `EIFN-07` |
| `EIFN-10` | [#38](https://github.com/mylonasc/vllm-voxstack-conversational/issues/38) | Production serving harness for custom engines (shared FastAPI layer, capability records, six rebuilt servers) | `EIFN-08` |

```mermaid
graph LR
  EIFN01[01 contracts v0.2] --> EIFN02[02 adapter protocol]
  EIFN01 --> EIFN03[03 conformance]
  EIFN02 --> EIFN03
  EIFN02 --> EIFN04[04 Cohere adapter]
  EIFN02 --> EIFN05[05 Pocket adapter]
  EIFN03 --> EIFN04
  EIFN03 --> EIFN05
  EIFN04 --> EIFN06[06 STT + reasoning]
  EIFN05 --> EIFN07[07 TTS incremental]
  EIFN06 --> EIFN08[08 profile routing]
  EIFN07 --> EIFN08
  EIFN08 --> EIFN10[10 serving harness]
  EIFN03 --> EIFN09[09 nightly certification]
  EIFN06 --> EIFN09
  EIFN07 --> EIFN09
```

`EIFN-04`/`EIFN-05` stay the most *different* pair (batch/vLLM vs
streaming/CPU/cloning/single-lane) and now also establish the two serving
patterns every later engine reuses: vLLM image vs custom Dockerfile. P0 model
validation lands inside `EIFN-06`/`EIFN-07` as contract probes — not as eight
new production adapters before freeze.

## 9. Definition of done

1. Every engine image answers `GET /v1/models` with a v0.2 record, and
   conformance asserts declared == observed (including provenance).
2. The suite passes in fake mode in CI in under a minute, with no model loads;
   nightly it certifies the real images (vLLM + custom).
3. Adapter overhead is inside the §5 budget for both reference adapters.
4. Zero model-name branching outside the adapter registry; routing branches on
   capabilities + session profiles.
5. Adding an engine is: one adapter class, one registry row, one catalog row,
   one `engines/<family>/Dockerfile` + public image.
6. Unsupported voice / language / capability / cancel-op is rejected before
   the engine runs, with a typed, retryable-or-not error.
7. Deltas are revisable (replace-by-id), ordered (`seq`), cancellable with
   ack, and cleaned up; duplex profiles own their turns without gateway
   interference.

## 10. Deferred

Out of scope here, kept with their reasoning in
`docs/notes/deferred-interfaces.md`:

- **§1 RTVI** — the client↔agent edge. Revisit when the demo UIs are
  reworked; it is not needed to unify engines.
- **§2 RCS expression** — TTS delivery markup. Perception rides optionally
  in §4.1; expression stays deferred until a backend declares deliveries
  (alpha standard, keep behind an adapter).
- **§3 Continuous transformation** — translation/voice-conversion without
  conversational turns. Profile reserved in §4.3; implementation deferred
  (Hibiki-class when needed).
- **§4 Manifest-generated deployment** — images and compose wiring are in
  (§4.6); generating them from manifests waits until `EIFN-08` makes the
  capability record the source of truth.
