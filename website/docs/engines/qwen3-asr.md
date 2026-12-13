---
title: Qwen3-ASR (batch STT)
---

# Qwen3-ASR

Batch STT on the shared harness (1.7B; 0.6B also in the catalog).
Streaming mode is unmeasured and undeclared — batch only.

- **Weights**: `Qwen/Qwen3-ASR-1.7B-hf` — Apache-2.0.
- **Image**: `engines/qwen3-asr`.
- **Ports**: host **8012** → container **8012** (`qwen3-asr` in
  `engines/ports.py`).
- **Device policy**: GPU or CPU (`QWEN_ASR_DEVICE`; CPU uses
  `QWEN_ASR_DTYPE=float32`).
- **Capabilities**: `transcribe-batch`, shared-server concurrency.

Evidence: [Qwen3-ASR spike](../spikes/qwen3-asr).
