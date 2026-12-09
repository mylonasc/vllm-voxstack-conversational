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
