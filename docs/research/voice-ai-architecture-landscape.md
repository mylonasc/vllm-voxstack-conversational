# Voice AI architecture landscape

**Exploratory research brief · 13 December 2026 · v0.1**

> Working document in `docs/research/` — excluded from the published site.
> Tracks issue #72. Section 11 records the VoxStack context this research
> starts from; sections 1–10 are the landscape brief proper.

## 1. Purpose and scope

This document is a starting point for future architectural investigation of voice AI systems. It is not a product selection, ranking, proposed redesign of VoxStack, or commitment to a particular architecture. Projects may be useful as deployable components, reference implementations, sources of architectural patterns, or comparative baselines. A project can occupy several roles at once.

The overarching interest is in architectures that make speech models and inference runtimes easy to replace while keeping software boundaries clean and preserving as much model quality, latency, throughput and native functionality as practical. The scope includes:

- Offline and batch speech-to-text (STT/ASR), text-to-speech (TTS), translation, diarization and audio processing.
- Interactive and streaming speech APIs, including standalone STT and TTS.
- Real-time conversational agents, both cascaded (STT → LLM → TTS) and native audio-to-audio / multimodal models.
- Model integration, packaging, container creation, deployment, scaling and lifecycle management, including self-hosted Kubernetes.
- Developer ergonomics, experimentation, reproducibility, evaluation and operational concerns.

No final comparison dimensions, weights, model families, target hardware, deployment topology, languages, licensing constraints or latency budgets have been selected. Kubernetes is of interest, but is not a filter for inclusion. Batch and conversational workloads should both remain in scope.

**Evidence level:** lightweight review of public repository READMEs and documentation linked below. Architectural interpretations and investigation questions are not verified implementation properties. No repositories were cloned, workloads executed, code paths audited, or performance benchmarks independently measured. Documentation reflects the review date rather than pinned commits; revalidate before relying on it.

## 2. Architectural landscape

Voice AI is not one layer of software. The following map is a vocabulary for organizing research, not a proposed mandatory stack.

| Layer / concern | Typical responsibilities | Illustrative projects or technologies |
|---|---|---|
| Models and artifacts | Weights, tokenizers, audio codecs, voice assets, model cards, licensing | Whisper, Voxtral, Parakeet, Qwen3-ASR, Qwen3-TTS, Kokoro, Piper, native speech-to-speech models; Hugging Face Hub |
| Model runtimes / inference | Execution, quantization, scheduling, batching, memory management, hardware kernels | vLLM, vLLM-Omni, Transformers, faster-whisper/CTranslate2, NeMo, MLX, ONNX Runtime, llama.cpp |
| Speech and general model serving | Stable endpoints, model loading, streaming, request validation, runtime adaptation | Speaches, LocalAI, NVIDIA Riva/Speech NIM, Deepgram, LumenVox, BentoML |
| Packaging and deployment | Dependency isolation, model recipes, image generation, declarative deployment, model revisions | BentoML, VoxStack factory, KServe, Helm, Kubernetes, Ray Serve |
| Media and audio processing | Audio capture, codecs, buffering, resampling, VAD, echo cancellation, transport | LiveKit, Pipecat transports, Hugging Face speech-to-speech, FFmpeg, Silero VAD |
| Conversational orchestration | Turn detection, partial transcripts, response generation, interruption, tools, session state | Hugging Face speech-to-speech, Pipecat, LiveKit Agents, VoxStack, native realtime model APIs |
| Batch workflow orchestration | Job queues, dataset partitioning, retries, checkpoints, output artifacts | BentoML task queues, Kubernetes Jobs, KServe batch mechanisms, Ray Data, workflow engines |
| Integration / application | Combining models, services, clients and operational interfaces into a usable system | VoxStack, Hugging Face speech-to-speech, BentoVoiceAgent, applications using Pipecat or LiveKit |
| Evaluation and observability | Quality, latency, resource use, tracing, reproducibility, regression tests | Project-specific benchmark harnesses, model evaluation tools, OpenTelemetry, Prometheus |

The categories overlap deliberately. An inference engine can expose a realtime protocol, an orchestration framework can embed a local model, and a serving platform can also manage deployment. Whether overlap is beneficial or redundant depends on the use case and the boundaries actually implemented.

### Representative workload paths

```mermaid
flowchart LR
    A[Audio / text files] --> B[Batch scheduler or job workers]
    B --> C[STT / TTS / audio inference]
    C --> D[Transcripts / audio / metadata]
    E[Live client] <--> F[Media transport and session]
    F <--> G[Turn and conversation orchestration]
    G <--> H[STT / LLM / TTS services]
    F <--> I[Native realtime audio model]
```

The cascaded and native paths can coexist. The batch path may use the same model implementation or weights as a live path but need different scheduling, hardware allocation, buffering or inference parameters. A synchronous file-upload API is not necessarily a full batch job system; streaming a response from an uploaded file is not necessarily incremental microphone recognition.

## 3. At-a-glance project positioning

The entries below describe natural areas of interest rather than exhaustive features or verified compatibility. “Reference” means worth investigating, not an endorsement.

| Project | Architectural center of gravity | Batch / offline relevance | Realtime / agent relevance | Model-swapping angle |
|---|---|---|---|---|
| VoxStack | Integrated speech stack and deployment experiments | File transcription and reusable engines | Gateway and Pipecat-based agent | Catalog, validation, container recipes and lifecycle controls |
| Hugging Face speech-to-speech | Modular speech pipeline and realtime server | Individual handlers may be reusable; not primarily a batch scheduler | Cascaded local/remote voice agent | Configurable handlers, runtime choices and service adapters |
| Speaches | Dedicated speech inference service | File transcription, synthesis and translation | Streaming and Realtime API | Model selection and dynamic loading within supported backends |
| LocalAI | General-purpose multi-backend inference platform | Standalone speech APIs and local execution | Realtime API, speech and LLM capabilities | Model gallery, backend gallery and common API |
| vLLM / vLLM-Omni | Optimized model execution and serving | Throughput-oriented inference; exact modality support varies | Streaming and model-specific realtime interfaces | Runtime support and model implementation abstractions |
| NVIDIA Riva / Speech NIM | Optimized, packaged speech services | Offline ASR and synthesis, including documented batch options | Streaming speech services | Supported model families, profiles and customization |
| Deepgram | Commercial speech and voice-agent platform | Recorded audio transcription and speech services | Streaming and voice-agent API | Stable service APIs; primarily vendor-managed model catalog |
| LumenVox | Commercial speech and voice infrastructure | Verify bulk workflow support | Speech services and telephony-oriented integration | Vendor-defined speech services and configurations |
| BentoML / BentoVoiceAgent | Model-to-service packaging and composition | Custom APIs, queues and batching | Custom streaming/voice service composition | Python service interfaces, dependency and image isolation |
| Pipecat | Composable realtime processing / agent framework | Possible reuse of processors; not its primary focus | Frames, transports, services, agent pipelines | Service adapters and processor composition |
| LiveKit Agents | Realtime media and agent application framework | Possible provider reuse; not a batch platform | Sessions, RTC, tools, agent handoffs | STT/LLM/TTS plugins and realtime model adapters |
| KServe / Ray Serve | General scalable inference infrastructure | Batch mechanisms or separate batch systems | Online model serving, subject to streaming constraints | Runtime/deployment contracts and model composition |

## 4. Project notes and learning opportunities

### 4.1 VoxStack (`mylonasc/vllm-voxstack-conversational`)

**Sources:** [repository and README](https://github.com/mylonasc/vllm-voxstack-conversational), [project documentation](https://mylonasc.github.io/vllm-voxstack-conversational/).

**Positioning:** A containerized demonstration and integration stack spanning speech serving, deployment recipes and agent applications. Its documented baseline uses Voxtral ASR, Qwen TTS and vLLM-family runtimes, with Pipecat for conversation orchestration. The factory describes model combinations, checks them and generates Compose configuration; the admin/supervisor path manages engine processes. File transcription and browser demos are provided. (See §11 for the current repo state.)

**Potential architectural learning:**

- Keeping model runtimes separate from client-facing APIs; adapting heterogeneous speech protocols.
- Representing model/runtime compatibility and deployable configurations in a catalog.
- Comparing alternative engines within a common environment; isolating conflicting dependencies in containers.
- Readiness, lifecycle management, model reload behavior and deployment ergonomics.
- Connecting standalone speech services to a conversational agent.

**Overlap:** HF speech-to-speech in cascade integration; Speaches/LocalAI in speech API serving; BentoML in packaging; vLLM and Pipecat as dependencies or alternative integration points. These are not automatically competing products.

**Questions:** What is actually normalized at the gateway? Which model capabilities survive adaptation? How portable are the factory recipes to Kubernetes? The README describes a disruptive model reload and a single-GPU resource constraint for certain combinations. Is that a useful local-development pattern, a production limitation, or both? What differs between the baseline and custom harnesses? Kubernetes deployment was not verified; Compose support is documented.

### 4.2 Hugging Face `speech-to-speech`

**Source:** [repository and README](https://github.com/huggingface/speech-to-speech). Use the linked configuration, component, realtime engine, stateful STT, interruption and latency guides for deeper investigation.

**Positioning:** A composable speech-agent pipeline and server, not merely a model checkpoint or GPU inference engine. It provides a useful contrast to VoxStack's integration and deployment approach.

The documented cascade has VAD, STT, LLM and TTS stages connected through queues and separate threads. Stage implementations are configurable. The project supports in-process inference and external endpoints, a local audio client, a realtime server with WebSocket/WebRTC support, YAML configuration, and Docker Compose. The documented protocol is a core subset of the OpenAI Realtime API, not complete equivalence. The documentation also describes interruption handling, pipeline instance pooling and component-level latency reporting. [README](https://github.com/huggingface/speech-to-speech#readme)

**Conceptual reading of its architecture (not a verified call graph):**

```text
                         Realtime client
                               ↕
                    Session / media transport
                               ↕
        VAD → STT → LLM / tools → TTS → audio output
               ↕         ↕         ↕
          local or   local or   local or
          remote     remote     remote
          backend    backend    backend
```

**Potential architectural learning:**

- Handler interfaces and configuration-driven replacement of individual stages; reuse of local and remote implementations behind the same pipeline.
- In-process queues as an alternative to network-separated services; cancellation and backpressure across a realtime chain.
- Platform-specific implementations (e.g. Apple Silicon vs CUDA/CPU), native incremental STT vs completed-utterance transcription, and incremental TTS.
- API-facing session behavior and compatibility, local-first development, offline operation, and instrumentation of end-to-end latency.

**Overlap and complementarity with VoxStack:** Both assemble a configurable speech cascade and expose realtime functionality; HF speech-to-speech emphasizes the execution of the conversational pipeline, whereas VoxStack also explicitly explores speech-service packaging and deployment recipes. HF's endpoint adapters make separately served models a plausible integration option. For instance, a compatible model server could be consumed by HF's pipeline without embedding its runtime in that process. This is an integration hypothesis, not a tested recipe.

**Questions:** How much of a backend's native functionality is represented by the handler? Can it maintain a genuinely stateful streaming session? How do session isolation, model duplication, queue backpressure and GPU sharing behave under load? Some documented playback paths use a fixed audio sample rate; inspect whether this affects fidelity or introduces conversion overhead for a selected model. What would it take to reuse individual handlers for batch work, or deploy them independently? Docker Compose is documented; a Kubernetes-native lifecycle is not established by this review.

### 4.3 Speaches

**Sources:** [repository](https://github.com/speaches-ai/speaches), [documentation](https://speaches.ai/).

**Positioning:** A speech-oriented inference server with OpenAI-style APIs, backed by faster-whisper for recognition and Piper/Kokoro for synthesis. It documents dynamic model loading/offloading, CPU/GPU operation, Docker deployment, streaming and realtime functionality.

**Potential learning:** Narrow speech API boundaries; request-based model selection and cache eviction; lifecycle of loaded models; minimal standalone service design. Could supply speech endpoints to a separate agent or batch application.

**Questions:** How easy is adding a completely new inference runtime rather than a checkpoint of an existing family? Distinguish SSE transcription of files from true stateful microphone streaming. Inspect realtime session semantics, concurrency, batching and native feature coverage. An official Kubernetes chart was not established in this review.

### 4.4 LocalAI

**Sources:** [repository](https://github.com/mudler/LocalAI), [documentation](https://localai.io/), [Kubernetes installation](https://localai.io/docs/start/install/kubernetes/).

**Positioning:** A general AI serving platform spanning many modalities, with model/backend galleries, OpenAI-style APIs, speech recognition, synthesis and realtime capabilities. It has documented Kubernetes installation options.

**Potential learning:** Runtime extension interfaces, model manifests, model resolution, backend distribution, hardware specialization, process isolation and API normalization. Particularly useful as an example of a broad abstraction that supports heterogeneous engines.

**Questions:** Is a new model integrated via configuration, custom backend code or both? How are native streaming features surfaced? Compare lifecycle, memory usage and latency against direct execution of the same engine. Does the platform's breadth make a speech-only installation heavier, or does its modularity mitigate that? Validate exact backends and feature support rather than assuming every model supports every endpoint.

### 4.5 vLLM and vLLM-Omni

**Sources:** [vLLM](https://github.com/vllm-project/vllm), [vLLM-Omni](https://github.com/vllm-project/vllm-omni), [vLLM documentation](https://docs.vllm.ai/), [Omni documentation](https://docs.vllm.ai/projects/vllm-omni/en/latest/).

**Positioning:** Performance-focused inference runtimes and model servers, rather than general agent frameworks. vLLM originates in language-model serving; its supported speech models/interfaces should be checked per release. Omni extends serving to multimodal and multi-stage model architectures, including audio, TTS and selected native realtime models.

**Potential learning:** Model registration, scheduling and batching, stage separation, distributed execution, resource allocation, efficient streaming output and preservation of model-specific execution graphs. Useful as both a direct performance baseline and a backend behind higher-level abstractions.

**Questions:** Which streaming modes and hardware optimizations apply to each speech model? What is lost when a model is wrapped in a generic endpoint? Can engine-native batching be preserved with external orchestration? Are speech sessions supported by the selected model and runtime revision?

### 4.6 NVIDIA Riva / Speech NIM

**Source:** [NVIDIA Speech NIM documentation](https://docs.nvidia.com/nim/speech/latest/).

**Positioning:** GPU-oriented packaged speech microservices, with documented ASR and TTS model support, customization, offline/streaming usage and Docker/Helm deployment. Riva and Speech NIM are related NVIDIA offerings; examine the exact product and release rather than assuming identical features.

**Potential learning:** Containerized optimized runtimes, supported-model matrices, hardware profiles, model caching, streaming service APIs, deployment recipes and independent service scaling.

**Questions:** What can be replaced within the supported catalog or custom-model pathways? Which optimizations depend on NVIDIA hardware? What access and licensing terms apply to the intended environment? Use it as a reference for production packaging even if commercial adoption is not pursued.

### 4.7 Deepgram

**Sources:** [self-hosted documentation](https://developers.deepgram.com/docs/self-hosted-introduction), [TTS deployment](https://developers.deepgram.com/docs/deploy-tts-services), [voice agent API](https://deepgram.com/product/voice-agents).

**Positioning:** Commercial speech services with hosted and enterprise self-hosted deployment paths, including Kubernetes; also a voice-agent offering. It addresses recorded and live audio use cases.

**Potential learning:** Separation of service access and model inference, public API ergonomics, streaming protocols, operational guidance and packaging of production speech workloads. Compare model API contracts even when implementation source is unavailable.

**Questions:** Where are third-party model/provider integrations allowed versus vendor-controlled model choices? How much of the architecture is publicly inspectable? Verify licensing, feature availability and access to images before testing.

### 4.8 LumenVox

**Sources:** [vendor site](https://lumenvox.com/), [published Kubernetes Helm chart](https://artifacthub.io/packages/helm/lumenvox/lumenvox).

**Positioning:** Commercial speech infrastructure with ASR, TTS and voice-related services; the published Helm chart documents Kubernetes deployment. Potentially relevant for enterprise and telephony-oriented service patterns.

**Potential learning:** Speech service configuration, deployment topology, separation of components, operational integration with voice applications.

**Questions:** Which interfaces, streaming modes, model customization and batch workflows are actually supported? The chart confirms a deployment reference, not unrestricted model interchangeability. Source-level detail and access were not assessed.

### 4.9 BentoML / BentoVoiceAgent

**Sources:** [BentoML](https://github.com/bentoml/BentoML), [BentoVoiceAgent](https://github.com/bentoml/BentoVoiceAgent), [Yatai Kubernetes documentation](https://docs.yatai.io/en/latest/).

**Positioning:** General-purpose Python inference-service construction and packaging. BentoML documents container generation, dependency configuration, model composition, dynamic batching and task queues. BentoVoiceAgent is a related application reference to inspect, not assumed to provide every BentoML capability.

**Potential learning:** Converting inference code into reproducible deployment artifacts; typed service contracts, per-service dependency isolation, multi-model composition, asynchronous execution and model-serving performance controls. Investigate Kubernetes deployment tooling separately, including current maintenance status of Yatai and alternatives.

**Questions:** How much custom code is required for native streaming speech and full-duplex sessions? How do batching/queue abstractions interact with per-session model state? Compare Bento-generated containers against native runtime images. What is the boundary between application-specific wrappers and reusable model recipes?

### 4.10 Pipecat

**Sources:** [repository](https://github.com/pipecat-ai/pipecat), [documentation](https://docs.pipecat.ai/).

**Positioning:** A voice-first realtime agent and multimodal application framework. It composes processors, services and transports into event/frame-oriented pipelines; VoxStack uses it for conversational orchestration.

**Potential learning:** Frame types, service adapters, pipeline control flow, streaming data, interruption propagation, tool calls, parallel processing and transport abstraction. A useful independent study of how a conversation can remain decoupled from the models performing recognition and synthesis.

**Questions:** How well can a custom local or remote engine adapter expose native events, timestamps and controls? What happens when a service is non-streaming, slow or unable to cancel? How much application logic is tied to the framework? It does not itself remove the need to choose and deploy inference engines.

### 4.11 LiveKit Agents

**Sources:** [Agents repository](https://github.com/livekit/agents), [documentation](https://docs.livekit.io/agents/), [self-hosting documentation](https://docs.livekit.io/home/self-hosting/).

**Positioning:** A realtime voice-agent framework integrated with LiveKit media infrastructure. Its session API accepts cascaded speech/language components or realtime model adapters. The media server, agent workers, inference services and hosted inference offerings are distinct concerns.

**Potential learning:** WebRTC/session boundaries, provider plugins, turn detection, agent lifecycle and handoffs, tool execution, dispatch, and how realtime media infrastructure integrates with model serving.

**Questions:** Can provider-specific features be accessed without bypassing the abstraction? How much of the system can be self-hosted for a given configuration? How does media transport and worker dispatch affect latency, scaling and session recovery? What could be shared with an offline application without importing unnecessary realtime logic?

### 4.12 KServe and Ray Serve (adjacent infrastructure)

**Sources:** [KServe](https://kserve.github.io/website/), [Ray Serve](https://docs.ray.io/en/latest/serve/index.html), [KubeRay](https://docs.ray.io/en/latest/cluster/kubernetes/index.html).

**Positioning:** General inference deployment and scaling references, not speech-specific turnkey stacks. KServe provides Kubernetes model-serving abstractions; Ray Serve provides programmable distributed model services and composition. Treat batch inference support, online serving and realtime transport compatibility as separate questions.

**Potential learning:** Declarative resource specifications, runtime selection, revision management, multi-model graphs, autoscaling and resource scheduling. Relevant to the deployment concerns of VoxStack, BentoML and other serving projects.

**Questions:** How do long-lived bidirectional streams interact with routing, scaling and rollouts? Which runtime/transport contracts need custom extensions? Can inference and job processing be reused without enforcing one common scheduling policy?

## 5. Cross-cutting architectural patterns to explore

These are candidate patterns, not prescribed design decisions or conclusions about any one repository.

| Pattern | Potential value | Potential tension / trade-off |
|---|---|---|
| Ports and adapters / dependency inversion | Application logic independent of runtime or provider | Adapter proliferation; semantic differences hidden by uniform method signatures |
| Capability-aware interface | Exposes streaming modes, timestamps, voice cloning, prosody and other optional features | More complex clients than a lowest-common-denominator interface |
| Separate batch and streaming contracts | Reflects different lifecycle and performance requirements | Duplicate paths unless shared primitives are factored carefully |
| Model registry and typed recipes | Discoverability, validated combinations, reproducibility | Stale compatibility metadata; dependency maintenance |
| In-process handlers | Lower transport overhead, simpler local deployment, access to native tensors/state | Dependency conflicts, shared failure domain, limited independent scaling |
| Service-per-runtime or model | Independent scaling, dependency isolation, clear operational boundaries | Serialization, network hops, buffering, model warm-up and coordination |
| Model pools / dynamic loading | Flexible model selection and resource sharing | Cold starts, cache thrash, session affinity and eviction risks |
| Immutable deployments / revisions | Reproducible rollout, rollback and canary testing | Extra resources for overlapping old and new replicas |
| Queue or frame-based orchestration | Composable stages and explicit data flow | Backpressure, event ordering, cancellation and state ownership |
| Native multimodal speech-to-speech | Potentially fewer handoffs and richer acoustic context | Less independent control of STT/LLM/TTS; different evaluation and observability needs |
| Protocol compatibility | Existing clients and replaceable services | Same protocol does not imply same semantics or supported features |
| Native escape hatches | Preserve model-specific functionality and optimized paths | Risk of leaking implementation details into application code |

### Model swapping is more than replacing a model identifier

Distinguish at least five forms of substitution:

1. **Checkpoint substitution:** different weights within the same architecture and runtime.
2. **Runtime substitution:** same model through a different execution engine or optimization strategy.
3. **Model-family substitution:** different models for the same task, with potentially different I/O and capabilities.
4. **Provider/location substitution:** in-process, self-hosted remote service, or hosted API.
5. **Pipeline substitution:** changing the composition itself, including a cascaded pipeline versus a native audio-to-audio model.

Also distinguish changes at configuration/build time, startup, deployment revision, per request, or within an ongoing session. Mid-session replacement of a stateful model may require resetting or reconstructing state; it is not inherently transparent.

### Candidate contract sketch (for discussion only)

```text
ModelDescriptor
  model id, revision, task, runtime, hardware, license, capabilities
  supported audio formats, languages, streaming modes, native settings

STT
  transcribe(audio, options) -> transcript + optional metadata
  open_stream(options) -> stateful input/event session

TTS
  synthesize(text, options) -> audio + metadata
  open_stream(options) -> incremental text/audio session (if supported)

RealtimeSpeechModel
  open_session(options) -> bidirectional audio / text / tool events

Lifecycle / deployment (separate from inference calls)
  resolve recipe, load/warm, health/readiness, drain/unload, deploy revision
```

A streaming interface should define partial vs final outputs, timestamps, flow control, cancellation and end-of-stream behavior. TTS audio chunking alone does not imply support for incremental text input. Native model controls may be represented as typed extensions or separate specialized interfaces; avoid silently discarding unsupported options. This sketch should be challenged against existing implementations, not adopted by default.

## 6. Future comparison dimensions (unweighted and non-exhaustive)

Use only the dimensions relevant to a later investigation. Do not collapse these into an overall score without agreed workload-specific priorities.

| Dimension | Example questions or measurements |
|---|---|
| Architectural boundaries | What owns inference, model state, conversation state, transport, scheduling and deployment? How do dependencies flow? |
| Extensibility | Steps, changed files and code needed to add a model, runtime or provider; contract tests; plugin discovery |
| Model feature coverage | Languages, timestamps, diarization, contextual biasing, voice control/cloning, prosody, native sample rate, audio codecs |
| API fidelity | Endpoint schema, streaming event semantics, errors, authentication, cancellation; exact compatibility coverage |
| Batch workload | Offline jobs, long-file chunking and stitching, retry/resume, deterministic outputs, batch size, queue latency, audio-hours per GPU-hour |
| Realtime STT | Partial transcript latency, stability and revisions, endpointing delay, word/character error rate, streaming state |
| TTS | Time to first playable audio, realtime factor, naturalness, intelligibility, voice similarity, prosody, continuity, sample rate |
| Agent behavior | End-of-user-turn to first audible reply, interruptions, cancellation latency, false end-of-turn detection, tools and handoffs |
| Native audio-to-audio | Full-duplex behavior, acoustic grounding, expressiveness, tool integration, quality and session state |
| Inference efficiency | p50/p95/p99 latency, throughput, peak VRAM/RAM, GPU utilization, concurrency, cold/warm starts, cost per workload unit |
| Abstraction overhead | Resampling, encoding, serialization, network hops, Python copies, buffering, scheduling contention, lost optimization opportunities |
| Model lifecycle | Loading, warm-up, eviction, revision rollout, session draining, rollback, failure recovery and shared GPU scheduling |
| Deployment | OCI images, dependency pinning, model caches, offline operation, Kubernetes manifests/Helm/operators, secrets and GitOps |
| Operational robustness | Readiness, observability, logs, metrics, traces, load tests, queue limits, backpressure, error recovery, isolation |
| Security and governance | Authentication, tenant boundaries, audio/transcript retention, artifact provenance, model and software licenses, commercial access |
| Developer experience | Configuration clarity, local iteration, testability, documentation, maintenance, release cadence and complexity |

### Performance-preservation principles to test

- Use the model's native recommended inference path as a baseline before attributing changes to a wrapper or orchestration framework.
- Compare equivalent model revisions, hardware, precision, decoding settings, audio preprocessing and output settings whenever possible.
- Separate quality from serving efficiency. A lower-precision or different decoding configuration may improve throughput while changing quality.
- Report both component timings and user-perceived latency. For TTS, first generated bytes are not necessarily first playable audio; for agents, include turn detection and client playback.
- Test offline throughput and interactive latency under representative load, including concurrent batch and realtime traffic if that is relevant. A shared service may need separate queues, replicas or priorities.
- Inspect whether adapters preserve native streaming and batching, or emulate them using chunking, repeated inference or extra buffering.
- Keep a direct engine path for comparison, but do not assume network-separated or in-process designs will always win.

## 7. Possible future investigations

No order or commitment is implied. A later research task could select one or several of these:

- **Repository architecture walk-through:** map modules, interfaces, dependencies, call graphs, state ownership, configuration and extension points. Compare design patterns rather than feature count.
- **Model addition exercise:** integrate a new STT or TTS family in multiple projects, record required changes, runtime constraints and exposed capabilities.
- **Same-model serving comparison:** run an identical checkpoint directly and through adapters/services; isolate quality and performance differences.
- **Batch vs realtime:** run a representative long-form transcription or synthesis workload alongside an interactive pipeline. Compare scheduling and reuse strategies.
- **Agent comparison:** connect equivalent speech services to HF speech-to-speech, Pipecat and LiveKit Agents; examine turn-taking, interruption, transport and tool semantics.
- **Native audio model comparison:** study models and runtimes that bypass explicit STT/LLM/TTS boundaries, without treating the cascade as the only architecture.
- **Deployment comparison:** package an engine, deploy locally and to Kubernetes, test cold starts, rollouts, observability and GPU utilization. Study BentoML, KServe, native Helm, VoxStack recipes and vendor charts.
- **Interoperability exercise:** pair existing speech servers with agent frameworks using documented protocols; record missing events, capability mismatches and any model-specific adapters.
- **Code reuse assessment:** identify patterns or modules worth learning from or adopting, separately from whether a whole project should be deployed.

## 8. Expandable reading list

These are adjacent leads, not additional audited candidates. The landscape is intentionally not exhaustive.

| Topic | Potential references |
|---|---|
| Model hub, baseline implementations | [Hugging Face Hub](https://huggingface.co/models), [Transformers](https://github.com/huggingface/transformers) |
| Specialized ASR | [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [NeMo](https://github.com/NVIDIA/NeMo), [Whisper](https://github.com/openai/whisper) |
| Native speech-to-speech | [Moshi](https://github.com/kyutai-labs/moshi), [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) |
| Multimodal serving | [SGLang](https://github.com/sgl-project/sglang), [Triton Inference Server](https://github.com/triton-inference-server/server) |
| Local and hardware-specific runtimes | [MLX](https://github.com/ml-explore/mlx), [llama.cpp](https://github.com/ggml-org/llama.cpp), [ONNX Runtime](https://github.com/microsoft/onnxruntime) |
| Batch and deployment | [Ray Data](https://docs.ray.io/en/latest/data/data.html), [Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/), [Argo Workflows](https://github.com/argoproj/argo-workflows), [Helm](https://helm.sh/) |
| Audio utilities and evaluation | [Silero VAD](https://github.com/snakers4/silero-vad), [FFmpeg](https://ffmpeg.org/), [JiWER](https://github.com/jitsi/jiwer), [OpenTelemetry](https://opentelemetry.io/) |

## 9. Research record template

Copy this section for each future repository, model, or architectural experiment. Keep observations separate from interpretations.

```yaml
subject: null
repository_or_docs_url: null
review_date: null
commit_or_release: null
workload: null                 # batch / offline / streaming / agent / native realtime
model_and_revision: null
runtime_and_version: null
hardware_and_precision: null
architectural_layers: []
interfaces_and_protocols: []
model_extension_points: []
state_and_lifecycle_ownership: null
native_capabilities_preserved: []
limitations_or_adaptations: []
deployment_and_packaging: null
performance_evidence: []
quality_evidence: []
source_locations: []
patterns_worth_learning: []
observations: []
hypotheses: []
open_questions: []
```

For each concrete performance result, also record dataset, preprocessing, concurrency, sample rate, decoding settings, warm/cold state, measurement boundary, software environment and raw results. Distinguish upstream documentation, inspected code, measured evidence and architectural inference.

## 10. Working summary

VoxStack, HF speech-to-speech, Speaches, LocalAI, vLLM-family runtimes, BentoML, commercial speech microservices, Pipecat and LiveKit occupy overlapping but different parts of the voice AI landscape. HF speech-to-speech is a particularly relevant additional reference for configurable pipeline execution and local/remote backend substitution; VoxStack is useful for studying integrated speech services and deployment recipes. Neither should be treated as the target design in advance.

The open research question is how different architectural patterns enable model/runtime substitution, maintain clean application boundaries and retain native performance and capabilities across diverse offline and live workloads. The next analysis may be about architecture, model-serving performance, deployment, application integration, or something else. This document deliberately leaves those choices open.

## 11. VoxStack context (December 2026)

Where VoxStack stands as this research begins, so future notes can be read against a concrete baseline rather than the brief's generic positioning in §4.1.

**Layout.** Python gateway (`app/`), voice agent (`apps/agent`, Pipecat pipeline), admin UI (`apps/admin`), vLLM supervisor (`apps/supervisor`), engine spikes (`spikes/`), deployment (`deploy/`), docs site (`website/`).

**Current architecture (branch `apps-refactoring`, PR #71 under review).** Three concepts are kept distinct: the factory catalog (what may be deployed), desired Compose bindings (`ENGINE_BINDINGS`: exact model, role, runtime, internal URL per slot), and live gateway inventory (`GET /engines`: configured vs observed model, readiness, capabilities — no upstream URLs exposed). Canonical speech routes dispatch to the selected binding and assert the exact model; unconfigured requests keep the legacy resident path. Each agent call pins its STT/TTS engine, model, language and voice. Admin shows observed engine status with a read-only local Compose preview; it does not start or stop custom engines. An opt-in CLI switches owned CPU-only Compose projects with ownership, preflight and identity verification. CI runs the Pipecat tests with an 85% coverage gate.

**Known constraints.** Single 24 GB GPU discipline with strictly sequential GPU work; CPU-first custom engines coexist with residents while GPU-attached engines need the other side stopped. GPU transition automation is explicitly out of scope (tracked in #70). Kubernetes deployment is unverified; Compose is the documented target.

**What this research is for.** The questions in §4.1 are still open: what the gateway actually normalizes, which capabilities survive adaptation, how portable factory recipes are, and where the cascade-vs-native boundary should sit. Use this brief's projects as references for those questions — especially HF speech-to-speech for pipeline execution and LocalAI/BentoML/KServe for packaging and deployment — without treating any of them as the target design.
