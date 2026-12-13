---
title: Nemotron streaming (batch STT)
---

# Nemotron streaming

NVIDIA Nemotron streaming ASR, served batch-today over the shared
harness. Chunked streaming exists upstream but is undeclared here.

- **Weights**: `nvidia/nemotron-speech-streaming-en-0.6b` —
  nvidia-open-model license.
- **Image**: `engines/nemotron-streaming`.
- **Ports**: host **8018** → container **8018** (`nemotron-streaming` in
  `engines/ports.py`).
- **Device policy**: GPU or CPU (`NEMOTRON_DEVICE`); `cuda` backends need
  the residents stopped on 24 GB.
- **Capabilities**: `transcribe-batch`, English, `chunk_ms` extra in
  {80, 160, 560, 1120}, **single-lane** concurrency. Short clips can
  show truncated tails (chunker artifact) — verify before trusting output.

Evidence: [Nemotron spike](../spikes/nemotron-stt).
