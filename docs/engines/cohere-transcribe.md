# Cohere Transcribe 2.0 (batch STT reference)

Batch-only transcription (no streaming mode) with word-level timestamps out of
the box. Served by its own image, not the stack's vLLM-Omni base.

- **Contract:** `transcribe-batch`; `partials: none`; `timestamps: word`;
  `timestamp_granularities` accepted via `extras`. Explicit `language`
  recommended on short clips.
- **Parity note:** GGUF Q8_0 was transcript-identical to BF16 on 42 clips —
  quantization is free only when a parity run proves it.
- **Serving:** `engines/cohere-transcribe/Dockerfile` from
  `vllm/vllm-openai:cohere-asr-v2`; model served as `cohere`.
- **Adapter:** `cohere-transcribe` (`app/adapters/cohere.py`), with typed
  HTTP→taxonomy error mapping.
- **License:** Cohere gated weights (accept terms + `HF_TOKEN`).
- **Evidence:** spike 002.
- **Links:** [Hugging Face](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
