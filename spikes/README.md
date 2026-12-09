# Spikes

A spike is a time-boxed experiment that answers one question about the stack
(alternative model, runtime, or protocol). Spikes live here so their code and
evidence survive after the benchmark is done — nothing in `app/`, `admin/`,
`agent/` or `supervisor/` may import from a spike, and spikes are excluded
from lint and coverage.

## Conventions

* One directory per spike: `NNN-short-name/`, numbered in creation order.
* Each spike is self-contained: its own `README.md`, scripts,
  `requirements.txt`, and `results/` (committed). Large generated data
  (audio, model weights, HF caches) goes in `data/` and is git-ignored.
* The README answers: **question**, **status**, **branch**, **method**,
  **results**, **follow-ups**.
* Status is one of `open` (running), `complete, proposal open` (measured,
  decision pending), `closed` (adopted / rejected, with what happened).

## Index

| # | Spike | Question | Status |
| --- | --- | --- | --- |
| 001 | [voxserve-tts](001-voxserve-tts/) | Can VoxServe replace/improve the engines? | closed — not adopted as runtime; SSE streaming finding merged into gateway |
| 002 | [cohere-transcribe-stt](002-cohere-transcribe-stt/) | Can Cohere Transcribe 2.0 replace/complement Voxtral STT? | complete, proposal open — 3.3% WER batch candidate |
| 003 | [libra-tts](003-libra-tts/) | Can Libra-TTS replace/complement Qwen3-TTS? (issue #2) | complete, proposal open — PR #8; 12.5× RTF GPU, 1–2× CPU |
| 004 | [granite-stt](004-granite-stt/) | Can Granite TurboCTC serve as the stack STT? (issue #5) | complete, proposal open — PR #9; 131× GPU / 40× CPU |
| 005 | [qwen3-asr](005-qwen3-asr/) | Can Qwen3-ASR serve as the stack STT? (issue #6) | complete, proposal open — PR #10; vLLM-servable, best de/ja |
| 006 | [pocket-tts](006-pocket-tts/) | Can Pocket TTS take TTS off the GPU? (issue #3) | complete, proposal open — PR #11; 81 ms TTFA CPU streaming |
| 007 | [nemotron-stt](007-nemotron-stt/) | Can Nemotron streaming ASR beat Voxtral on latency? (issue #4) | complete, proposal open — PR #12; ~20 ms partials, license-flagged |
