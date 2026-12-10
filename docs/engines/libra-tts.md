# Libra-TTS (delivery-chunked TTS)

Python library (CUDA graphs / ONNX) with a fixed 8-voice catalog and 12
styles; no server of its own. The spike defines a minimal OpenAI-compatible
SSE endpoint around it.

- **Contract:** `synthesize`; `output_streaming: delivery-chunked` — the SSE
  frames are delivery chunking, **not** in-talker streaming (TTFA ≈ E2E:
  ~744 ms CUDA, ~7.3 s ONNX). Styles travel via `extras`.
- **Voices:** `nina, sofia, aliya, maya, omar, jon, bob, sam`; no cloning.
- **Concurrency:** CUDA graphs are not thread-safe — **single-lane**
  (lock + bounded queue, never threads).
- **Serving:** `engines/libra-tts/Dockerfile` (`LIBRA_BACKEND=cuda|onnx`;
  lock-serialized, scale by replicas).
- **Adapter:** `libra-tts` (`app/adapters/libra.py`).
- **License:** Apache-2.0.
- **Evidence:** spike 003.
- **Links:** [Hugging Face](https://huggingface.co/Ekam/Libra-TTS)
