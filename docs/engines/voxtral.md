# Voxtral realtime STT (incumbent)

Mistral's realtime speech-understanding model, served through a vLLM OpenAI-Realtime-style
WebSocket (`session.update` → `input_audio_buffer.append/commit` →
`transcription.delta/done`). The gateway's batch endpoint streams files through
this realtime path.

- **Contract:** `transcribe-batch` (native dispatch forbidden — see below) and
  `transcribe-streaming`; `partials: native` (append-only deltas, no ids);
  `turn_ownership: external`; no word timestamps.
- **Caveats (verified):** ignores the `language` field (byte-identical output
  for `el`/`en`/omitted; adapter reports `language: None`); Greek is
  unsupported and fails *without error* (transliteration garbage).
- **Serving:** `voxstack-vllm:local` (vLLM-Omni base), one model per process.
- **Adapter:** `voxtral-realtime` (`app/adapters/voxtral.py`).
- **License:** Apache-2.0 weights (Mistral).
- **Evidence:** spike 002.
- **Links:** [Hugging Face](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
