# Pocket TTS (true-streaming TTS reference)

Kyutai 100M model, CPU-first by design: true token-streaming
(`generate_audio_stream`, TTFA 81 ms CPU / 19 ms GPU). Pre-made voices plus
audio-prompt cloning (`hf://` or local wav), minted as `clone:<id>` via
`POST /v1/voices`.

- **Contract:** `synthesize`; `output_streaming: generation-streaming`;
  `voice_ref_kinds: [name, audio, clone]`; `voice_cloning: true`.
- **Concurrency:** not thread-safe upstream — **single-lane** (lock + bounded
  queue; overload → `429 engine_overloaded`).
- **Serving:** `engines/pocket-tts/Dockerfile` (CPU-first custom image around
  `spikes/006-pocket-tts/server.py`).
- **Adapter:** `pocket-tts` (`app/adapters/pocket.py`), with pre-dispatch
  voice validation and ordered `seq` deltas.
- **License:** CC-BY-4.0, gated weights (accept terms + `HF_TOKEN`).
- **Evidence:** spike 006; remote conformance green (113 ms TTFA vs 1497 ms
  E2E on CPU).
- **Links:** [GitHub](https://github.com/kyutai-labs/delayed-streams-modeling) ·
  [Hugging Face](https://huggingface.co/kyutai/pocket-tts)
