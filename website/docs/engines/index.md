---
title: Engine catalog
---

# Engine catalog

Every serving family behind one client interface: adding a model means
adding an adapter, never changing callers. Ports are canonical
(`engines/ports.py` is the single source of truth); a taken host port is
remapped with `VOXSTACK_PORT_<FAMILY>` without touching container ports.

## STT

| Engine | Image | Host → container | Device |
| --- | --- | --- | --- |
| [Voxtral realtime](/engines/voxtral) | `voxstack-vllm:local` | 8000 → 8000 | GPU resident (0.60 util) |
| [Cohere Transcribe](/engines/cohere-transcribe) | `vllm/vllm-openai:cohere-asr-v2` | 8021 → 8000 | GPU, exclusive swap-in |
| [Granite TurboCTC](/engines/granite-turboctc) | `engines/granite-turboctc` | 8007 → 8007 | GPU or CPU (float32) |
| [Qwen3-ASR](/engines/qwen3-asr) | `engines/qwen3-asr` | 8012 → 8012 | GPU or CPU (float32) |
| [Nemotron streaming](/engines/nemotron-streaming) | `engines/nemotron-streaming` | 8018 → 8018 | GPU or CPU, single-lane |
| [Kyutai STT](/engines/kyutai-stt) | `engines/kyutai-stt` | 8022 → 8022 | GPU or CPU (float32), single-lane |
| [faster-whisper](/engines/faster-whisper) | `engines/faster-whisper` | 8019 → 8019 | CPU-first (int8) |

## TTS

| Engine | Image | Host → container | Device |
| --- | --- | --- | --- |
| [Qwen3-TTS](/engines/qwen3-tts) | `voxstack-vllm:local` | 8002 → 8000 | GPU resident (0.18 util + 1 GB KV) |
| [Libra-TTS](/engines/libra-tts) | `engines/libra-tts` | 8005 → 8005 | CUDA or ONNX CPU, single-lane |
| [Pocket TTS](/engines/pocket-tts) | `engines/pocket-tts` | 8016 → 8016 | CPU-first, single-lane |

GPU residents hold ~60% + ~18% of a 24 GB card: on-demand GPU engines
need the residents stopped first, CPU-first engines coexist with them —
see [Operations & GPU discipline](/operations).
