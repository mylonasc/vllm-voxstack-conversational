# Qwen3-TTS CustomVoice (incumbent TTS)

Qwen3-TTS served through vLLM-Omni: buffered WAV vs SSE (`stream: true`) with
vLLM-Omni-specific base64-PCM framing. TTFA ≈ E2E buffered (~736 ms);
~15–27 ms streamed — true in-talker streaming.

- **Contract:** `synthesize`; `output_streaming: generation-streaming`;
  `voice_ref_kinds: [name]`.
- **Voices (verified catalog):** `ryan, vivian, aiden, serena, dylan, eric,
  sohee` (case-insensitive). Unknown names fail server-side with a bare 400 —
  the adapter validates pre-dispatch and raises `invalid_voice` instead.
- **Serving:** `voxstack-vllm:local` (vLLM-Omni base), `vllm-tts` service.
- **Adapter:** `qwen3-tts` (`app/adapters/qwen_tts.py`).
- **License:** Apache-2.0.
- **Evidence:** spike 001.
- **Links:** [GitHub](https://github.com/QwenLM/Qwen3-TTS) ·
  [Hugging Face](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)
