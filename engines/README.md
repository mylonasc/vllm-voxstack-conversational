# Engines catalog: `(repo, revision, quant, image)` per family

Source of truth for which weights run on which runtime. A pairing not listed
here is unvalidated — the contract requires recording, never assuming,
runtime compatibility. Certification results land here via EIFN-09.

| Family | Repo | Quant | Image | Concurrency | Status |
| - | - | - | - | - | - |
| [Voxtral realtime](voxtral.md) | `mistralai/Voxtral-Mini-4B-Realtime-2602` | BF16 | `voxstack-vllm:local` (vLLM-Omni base) | shared-server | incumbent, spikes |
| [Qwen3-TTS](qwen3-tts.md) | `Qwen/Qwen3-TTS-*-CustomVoice` | BF16 | `voxstack-vllm:local` | shared-server | incumbent, spikes |
| [Cohere Transcribe](cohere-transcribe.md) | `CohereLabs/cohere-transcribe-2.0-vllm` | BF16 | `vllm/vllm-openai:cohere-asr-v2` | shared-server | EIFN-04, spikes |
| Cohere Transcribe | `cstr/cohere-transcribe-2.0-GGUF` (`cohere-transcribe-2-q8_0.gguf`) | Q8_0 | CrispASR CPU wheel | n/a (offline eval) | parity run: transcript-identical to BF16 on 42 clips |
| [Granite TurboCTC](granite-turboctc.md) | `ibm-granite/granite-speech-5.0-470m-turboctc` | fp32 | transformers (custom server) | shared-server | spikes; word timestamps via `audio.cpp` only (undeclared) |
| [Qwen3-ASR](qwen3-asr.md) | `Qwen/Qwen3-ASR-1.7B-hf` (+0.6B in stack Omni image) | BF16 | stack vLLM-Omni / transformers | shared-server | spikes; streaming mode unmeasured, undeclared |
| [Nemotron streaming](nemotron-streaming.md) | `nvidia/nemotron-speech-streaming-en-0.6b` | BF16 | transformers (custom server) | **single-lane** (lock) | spikes; `chunk_ms` in {80,160,560,1120} |
| **Rejected:** Nemotron GGUF | published GGUF artifact | — | available runtime build | — | unloadable (`joint.out.bias` missing); quant artifacts must validate per runtime |
| [Libra-TTS](libra-tts.md) | Ekam/Libra-TTS weights | BF16/CUDA graphs, ONNX | custom SSE server | **single-lane** (lock) | spikes; SSE is delivery chunking, not native streaming |
| [Pocket TTS](pocket-tts.md) | kyutai/pocket-tts (gated, CC-BY-4.0) | fp32 | `engines/pocket-tts` (CPU-first) | **single-lane** (lock+queue) | EIFN-05, spikes |
| [faster-whisper](faster-whisper.md) | Systran/faster-whisper (`base` default) | int8 CPU | `engines/faster-whisper` | shared-server (unverified under load) | EIFN-06 baseline; certify in EIFN-09 |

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
