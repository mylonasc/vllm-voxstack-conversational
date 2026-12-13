---
title: faster-whisper (batch STT baseline)
---

# faster-whisper

CTranslate2 Whisper baseline — the cheapest CPU smoke test and the
reference WER point. Batch-only over the shared harness.

- **Weights**: Systran faster-whisper (`base` default, `tiny` for smoke;
  `WHISPER_MODEL_SIZE`) — MIT code, Whisper weights under their own terms.
- **Image**: `engines/faster-whisper`.
- **Ports**: host **8019** → container **8019** (`faster-whisper` in
  `engines/ports.py`).
- **Device policy**: CPU-first (`WHISPER_DEVICE=cpu`,
  `WHISPER_COMPUTE_TYPE=int8`); coexists with the residents.
- **Capabilities**: `transcribe-batch`, MIT, shared-server concurrency
  (unverified under load — certify before claiming it at scale).
