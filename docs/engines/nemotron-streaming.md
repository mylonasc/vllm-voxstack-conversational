# Nemotron streaming ASR (cache-aware STT)

NVIDIA 0.6B FastConformer-RNNT with an inference-time streaming knob
(`chunk_ms` in {80, 160, 560, 1120} → lookahead tokens): first partial in
~19–24 ms GPU / 75 ms CPU, throughput 8→43× RTF. English-only.

- **Contract:** `transcribe-batch` over HTTP with `chunk_ms` in `extras`;
  `partials: none` at the adapter (chunked streaming measured in-process by
  the spike). Timestamp support undeclared.
- **Concurrency:** the Transformers streaming path keeps generate state on the
  model object — **single-lane** (lock + replicas, never threads).
- **Compatibility (rejected pairing):** the only published GGUF is unloadable
  (`joint.out.bias` missing vs the available runtime). Quant artifacts must
  validate per runtime.
- **Serving:** `engines/nemotron-streaming/Dockerfile` (transformers,
  `DEVICE=cuda|cpu`; lock-serialized, scale by replicas).
- **Adapter:** `nemotron-streaming` (`app/adapters/nemotron.py`).
- **License:** NVIDIA Open Model License (commercially usable per the card).
- **Evidence:** spike 007.
- **Links:** [Hugging Face](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
