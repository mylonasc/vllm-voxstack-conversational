# Qwen3-ASR (batch STT)

Qwen3-Omni-foundation autoregressive ASR (1.7B, plus a 0.6B that loads in the
stack's existing vLLM-Omni image with no new serving code — the cheapest
integration of any candidate).

- **Contract:** `transcribe-batch`; `partials: none`; no timestamps from this
  path (a sibling forced-aligner model covers word timestamps as a separate
  capability). Hotwords/context prompting via the first-class `prompt` field
  demonstrably rescues proper nouns.
- **Streaming:** weights unify streaming and offline inference, but only the
  batch path was measured — undeclared until measured.
- **Serving:** `engines/qwen3-asr/Dockerfile` (transformers, `DEVICE=cuda|cpu`);
  the 0.6B checkpoint also loads in the stack vLLM-Omni image.
- **Adapter:** `qwen3-asr` (`app/adapters/qwen_asr.py`).
- **License:** Apache-2.0.
- **Evidence:** spike 005.
- **Links:** [Hugging Face](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)
