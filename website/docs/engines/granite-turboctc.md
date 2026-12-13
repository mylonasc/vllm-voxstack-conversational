---
title: Granite TurboCTC (batch STT)
---

# Granite TurboCTC

Greedy deterministic CTC decoding, ported from the upstream spike server.
Batch-only, over the shared FastAPI harness.

- **Weights**: `ibm-granite/granite-speech-5.0-470m-turboctc` — Apache-2.0.
- **Image**: `engines/granite-turboctc`.
- **Ports**: host **8007** → container **8007** (`granite-turboctc` in
  `engines/ports.py`). Remap with `VOXSTACK_PORT_GRANITE_TURBOCTC` when
  8007 is taken — and mirror it in the gateway's `ENGINE_BASE_URLS`.
- **Device policy**: GPU or CPU (`GRANITE_DEVICE`; CPU **requires**
  `GRANITE_DTYPE=float32`).
- **Capabilities**: `transcribe-batch`, languages de en es fr it nl pt,
  no timestamps (word timestamps only via `audio.cpp`, undeclared).

Evidence: [Granite spike](../spikes/granite-stt).
