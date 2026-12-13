# Kyutai STT (batch STT, streaming-native weights)

Delayed-streams ASR (Mimi streaming codec at 12.5 Hz + Moshi-style
decoder): text stream is shifted w.r.t. the audio stream by a fixed delay
(0.5s for the 1B, 2.5s for the 2.6B). Served batch-first over the shared
harness; realtime sessions stay undeclared until an EIFN-03 parity run.

- **Contract:** `transcribe-batch`; `partials: none`; no timestamps from
  this path. EN+FR (1B) or EN-only (2.6B accuracy anchor).
- **Streaming:** weights are streaming-native, but only batch is measured
  here — undeclared until measured (same rule as Qwen3-ASR).
- **Serving:** `engines/kyutai-stt/Dockerfile` (transformers
  `>=4.53`, `DEVICE=cuda|cpu` — CPU is first-class with `float32`).
- **Adapter:** `kyutai-stt` (`app/adapters/kyutai.py`).
- **License:** CC-BY-4.0.
- **Evidence:** issue #74.
- **Links:** [Hugging Face](https://huggingface.co/kyutai/stt-1b-en_fr)
