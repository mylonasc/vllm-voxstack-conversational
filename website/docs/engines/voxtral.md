---
title: Voxtral realtime (STT resident)
---

# Voxtral realtime

The incumbent STT engine: Mistral Voxtral served through stock vLLM on its
realtime WebSocket (`/v1/realtime`). Batch file transcription goes through
the same socket (`transcription.done` collected as the result) — Voxtral
has no batch endpoint, so this realtime path is by design, not a fallback.

- **Weights**: `mistralai/Voxtral-Mini-4B-Realtime-2602` (default; Arabic,
  3B, 24B and quant variants in the catalog) — Apache-2.0.
- **Image**: `voxstack-vllm:local` (stock vLLM; `supervisor/` owns
  `vllm serve` as the image entrypoint).
- **Ports**: host **8000** → container **8000** (`vllm-stt` in
  `engines/ports.py`); control port 8001 is internal to the Compose network.
- **Device policy**: GPU resident at 0.60 utilization (~15.6 GB on 24 GB).
- **Capabilities**: `transcribe-batch` + `transcribe-streaming`, no word
  timestamps; the engine ignores the language field (Greek was verified
  byte-identical across `el`/omitted — report no language rather than a
  false one).

Select it with `python -m factory plan --stt mistralai/Voxtral-Mini-4B-Realtime-2602 --tts …`.
