---
title: Kyutai STT (batch STT)
---

# Kyutai STT

Delayed-streams ASR served batch-today over the shared harness.
Streaming-native weights (Mimi + Moshi-style decoder); realtime
sessions are undeclared until measured.

- **Weights**: `kyutai/stt-1b-en_fr-trfs` (EN+FR, 0.5s delay) and
  `kyutai/stt-2.6b-en-trfs` (EN-only accuracy anchor, 2.5s delay) —
  CC-BY-4.0.
- **Image**: `engines/kyutai-stt`.
- **Ports**: host **8022** → container **8022** (`kyutai-stt` in
  `engines/ports.py`).
- **Device policy**: GPU or CPU (`KYUTAI_DEVICE`; CPU uses
  `KYUTAI_DTYPE=float32`).
- **Capabilities**: `transcribe-batch`, EN+FR, **single-lane**
  concurrency.

Evidence: issue #74.
