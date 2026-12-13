---
title: Libra-TTS (chunked TTS)
---

# Libra-TTS

Ekam Libra-TTS: 8 voices + 12 styles. Delivery is chunked (SSE relays
PCM frames), not native streaming — plan client buffering accordingly.

- **Weights**: Ekam/Libra-TTS (BF16/CUDA graphs, ONNX) — Apache-2.0.
- **Image**: `engines/libra-tts`.
- **Ports**: host **8005** → container **8005** (`libra-tts` in
  `engines/ports.py`).
- **Device policy**: CUDA backend (~3 GB VRAM — needs residents stopped
  on 24 GB) or ONNX CPU (`LIBRA_BACKEND=onnx`, `LIBRA_THREADS=16`);
  **single-lane** concurrency.
- **Capabilities**: `synthesize`, `style` extra. `language` is
  **required** (warmup uses voice `nina` + `en`).

Hear it in [Voice samples](../spikes/voices); evidence:
[Libra spike](../spikes/libra-tts).
