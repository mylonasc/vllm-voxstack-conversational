---
title: Qwen3-TTS (TTS resident)
---

# Qwen3-TTS

The incumbent TTS engine: Qwen3-TTS CustomVoice served through vLLM-Omni
with the fused single-stage deployment (one memory pool, fits alongside
the STT resident on 24 GB).

- **Weights**: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (default; 1.7B
  variant does **not** fit next to the STT resident — run it with STT
  stopped) — Apache-2.0.
- **Image**: `voxstack-vllm:local` (vLLM-Omni base; `--omni`,
  `--trust-remote-code`, fused `qwen3_tts_fused_single_gpu.yaml`).
- **Ports**: host **8002** → container **8000** (`vllm-tts` in
  `engines/ports.py`); control port 8001 internal.
- **Device policy**: GPU resident at 0.18 utilization + 1 GB KV
  (~6.1 GB on 24 GB).
- **Capabilities**: `synthesize`, voices `ryan vivian aiden serena dylan
  eric sohee`, SSE delivery chunking on `stream:true`.

Hear it against the other TTS engines in [Voice
samples](../spikes/voices).
