# faster-whisper (batch STT baseline)

SYSTRAN's CTranslate2 Whisper implementation (MIT): the established,
CPU-friendly reference for WER comparisons. No upstream server; the companion
`engines/faster-whisper/server.py` wraps `WhisperModel.transcribe` in the
OpenAI transcriptions contract.

- **Contract:** `transcribe-batch`; `timestamps: word` (when the server runs
  with word timestamps); language passes through, coverage undeclared until a
  parity run verifies it per checkpoint.
- **Serving:** `engines/faster-whisper/Dockerfile` (CPU; `av>=11,<14` pinned —
  1.2.1 breaks on av>=14). Concurrency unverified under load; certify in EIFN-09.
- **Adapter:** `faster-whisper` (`app/adapters/whisper.py`).
- **License:** MIT (code); Whisper weights under their own terms.
- **Evidence:** EIFN-06 baseline; remote conformance green (tiny CPU).
- **Links:** [GitHub](https://github.com/SYSTRAN/faster-whisper) ·
  [Hugging Face](https://huggingface.co/Systran/faster-whisper-tiny)
