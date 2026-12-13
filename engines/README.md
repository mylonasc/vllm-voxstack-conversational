## Devices and ports

Canonical host/container ports live in [`engines/ports.py`](../engines/ports.py)
(single source of truth; enforced by `tests/test_ports_registry.py`). Engine
host bindings were removed from the base compose file — only the gateway
(`:8100`), agent (`:8103`) and admin (`:8101`) bind host ports. Use
`deploy/compose.dev.yaml` for local engine access, and the gateway
`GET /engines/*` proxy for single-front-door access without any engine host
ports at all.

## Engines catalog: `(repo, revision, quant, image)` per family

Source of truth for which weights run on which runtime. A pairing not listed
here is unvalidated — the contract requires recording, never assuming,
runtime compatibility. Certification results land here via EIFN-09.

## Device policy (single shared GPU: RTX 4090 24 GB)

- **GPU-resident vLLM pair (compose base):** Voxtral STT + Qwen3-TTS, sized at
  0.60 / 0.18 GPU utilization. One model per vLLM process, always.
- **Dedicated vLLM image (swap-in):** Cohere runs instead of — not alongside —
  the base pair when VRAM is tight; the nightly certifies it standalone.
- **On-demand GPU servers:** Nemotron, Qwen3-ASR, Granite (cuda), Libra (cuda
  backend) start per task with `--gpus` and stop after; never alongside both
  vLLM services on a 24 GB card. All transformers images also run with
  `DEVICE=cpu` (float32) where latency permits.
- **CPU-first:** faster-whisper (int8), Pocket TTS, Libra (`onnx` backend, 16
  threads). No GPU needed.
- **Nightly** runs engines strictly sequentially for the same reason.

| Family | Repo | Quant | Image | Device | Concurrency | Status |
| - | - | - | - | - | - | - |
| [Voxtral realtime](../docs/engines/voxtral.md) | `mistralai/Voxtral-Mini-4B-Realtime-2602` | BF16 | `voxstack-vllm:local` (vLLM-Omni base) | GPU (vLLM) | shared-server | incumbent, spikes |
| [Qwen3-TTS](../docs/engines/qwen3-tts.md) | `Qwen/Qwen3-TTS-*-CustomVoice` | BF16 | `voxstack-vllm:local` | GPU (vLLM) | shared-server | incumbent, spikes |
| [Cohere Transcribe](../docs/engines/cohere-transcribe.md) | `CohereLabs/cohere-transcribe-2.0-vllm` | BF16 | `vllm/vllm-openai:cohere-asr-v2` | GPU (dedicated vLLM) | shared-server | EIFN-04, spikes |
| Cohere Transcribe | `cstr/cohere-transcribe-2.0-GGUF` (`cohere-transcribe-2-q8_0.gguf`) | Q8_0 | CrispASR CPU wheel | CPU (offline eval) | n/a (offline eval) | parity run: transcript-identical to BF16 on 42 clips |
| [Granite TurboCTC](../docs/engines/granite-turboctc.md) | `ibm-granite/granite-speech-5.0-470m-turboctc` | fp32 | `engines/granite-turboctc` | GPU or CPU | shared-server | spikes; word timestamps via `audio.cpp` only (undeclared) |
| [Qwen3-ASR](../docs/engines/qwen3-asr.md) | `Qwen/Qwen3-ASR-1.7B-hf` (+0.6B in stack Omni image) | BF16 | `engines/qwen3-asr` / stack vLLM-Omni | GPU or CPU | shared-server | spikes; streaming mode unmeasured, undeclared |
| [Nemotron streaming](../docs/engines/nemotron-streaming.md) | `nvidia/nemotron-speech-streaming-en-0.6b` | BF16 | `engines/nemotron-streaming` | GPU or CPU | **single-lane** (lock) | spikes; `chunk_ms` in {80,160,560,1120} |
| [Kyutai STT](../docs/engines/kyutai-stt.md) | `kyutai/stt-1b-en_fr-trfs` (+`2.6b-en-trfs` anchor) | BF16 (GPU) / fp32 (CPU) | `engines/kyutai-stt` | GPU or CPU | **single-lane** (lock) | issue #74; batch-first, streaming undeclared |
| **Rejected:** Nemotron GGUF | published GGUF artifact | — | available runtime build | n/a | — | unloadable (`joint.out.bias` missing); quant artifacts must validate per runtime |
| [Libra-TTS](../docs/engines/libra-tts.md) | Ekam/Libra-TTS weights | BF16/CUDA graphs, ONNX | `engines/libra-tts` | GPU (cuda) or CPU (onnx) | **single-lane** (lock) | spikes; SSE is delivery chunking, not native streaming |
| [Pocket TTS](../docs/engines/pocket-tts.md) | kyutai/pocket-tts (gated, CC-BY-4.0) | fp32 | `engines/pocket-tts` (CPU-first) | CPU-first (cuda opt.) | **single-lane** (lock+queue) | EIFN-05, spikes |
| [faster-whisper](../docs/engines/faster-whisper.md) | Systran/faster-whisper (`base` default) | int8 CPU | `engines/faster-whisper` | CPU-first | shared-server (unverified under load) | EIFN-06 baseline; certify in EIFN-09 |

## P0 validation backlog (contract probes, not productionization)

- Incremental TTS + voice conditioning: CosyVoice3, VibeVoice-Realtime,
  Kyutai TTS; Qwen3-TTS Base/VoiceDesign + CustomVoice incremental retest.
- Audio-native reasoning + turn-based fusion: Gemma 4 E2B, Qwen3-Omni.
- Native duplex: MiniCPM-o 4.5 + PersonaPlex or Moshi.
- Rich ASR/perception: VibeVoice-ASR, SenseVoice (faster-whisper baseline
  now in-tree).
- Runtime diversity: Kyutai STT, Sherpa-ONNX, SGLang-Omni/Riva; continuous
  transformation (Hibiki, reserved profile).

Each validates semantics before freeze; none is productionized without a
parity/certification run. Verify checkpoint licenses separately.
