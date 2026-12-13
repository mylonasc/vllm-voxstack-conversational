---
title: Cohere Transcribe (batch STT)
---

# Cohere Transcribe

Batch-only STT on its own vLLM image (vLLM-OpenAI with the Cohere ASR
plugin) — **not** the stack's vLLM base. Speaks OpenAI
`POST /v1/audio/transcriptions` with `verbose_json` word timestamps.

- **Weights**: `CohereLabs/cohere-transcribe-2.0-vllm` — gated, accept the
  terms and provide `HF_TOKEN`. (GGUF Q8_0 was transcript-identical to
  BF16 on the 42-clip spike set.)
- **Image**: `vllm/vllm-openai:cohere-asr-v2`. The base sets
  `ENTRYPOINT ["vllm", "serve"]`, so the repo `CMD` is model + flags only.
- **Ports**: host **8021** → container **8000** (`cohere-transcribe` in
  `engines/ports.py`).
- **Device policy**: exclusive GPU swap-in — stop the residents first
  (see [Operations](../operations)); always verify the served model id
  with `GET /v1/models` after starting.
- **Capabilities**: `transcribe-batch`, word timestamps, optional
  `timestamp_granularities` extra. The gateway adapter posts raw PCM but
  this server requires **WAV** — probe with real WAV files.

Evidence: [Cohere spike](../spikes/cohere-transcribe-stt).
