---
title: Pocket TTS (CPU-first TTS)
---

# Pocket TTS

Kyutai pocket-TTS (100M): CPU-first by design (~81 ms TTFA on CPU),
cloning-capable, holding a process-wide lock because upstream is not
thread-safe.

- **Weights**: `kyutai/pocket-tts` — **gated** (accept the license) +
  `HF_TOKEN`; CC-BY-4.0.
- **Image**: `engines/pocket-tts`.
- **Ports**: host **8016** → container **8016** (`pocket-tts` in
  `engines/ports.py`).
- **Device policy**: CPU-first (`POCKET_DEVICE=cpu`); coexists with the
  residents. **Single-lane** concurrency (lock + queue).
- **Capabilities**: `synthesize` (voices incl. `alba`; english/german
  models).

Hear it in [Voice samples](../spikes/voices); evidence:
[Pocket spike](../spikes/pocket-tts).
