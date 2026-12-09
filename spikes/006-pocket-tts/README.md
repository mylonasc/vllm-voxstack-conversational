# Spike 006 — Benchmark kyutai/pocket-tts (issue #3)

> Status: **open** (measuring) · Branch: `spike/006-pocket-tts`

## Question

Can [Pocket TTS](https://huggingface.co/kyutai/pocket-tts) (100M, CC-BY-4.0,
gated weights, CPU-first) take TTS off the GPU entirely — and does its
audio-prompt cloning replace our fixed CustomVoice speakers?

## Serving story

Python library (`TTSModel.generate_audio_stream` — true chunk streaming)
plus a demo web UI, but no OpenAI-compatible server. This spike wraps the
streaming generator in a minimal OpenAI SSE contract (`server.py`, stdlib,
no auth) that `app/adapters/pocket.py` (`PocketTTSAdapter`,
`supports_voice_cloning=True`) speaks. `voice` is a pre-made name or an
`hf://`/local prompt path. Voice states are cached (1 s to build); a
process-wide lock serializes synthesis (upstream documents NOT thread-safe).

## Method

Same 3 agent-domain texts as the other TTS spikes (`alba` voice), c=1,2,4
(9 requests/level), plus a 1-clip voice-clone run and a GPU spot-check.
WER spot-check of the saved wavs with an independent ASR pass.

```bash
python server.py --language english --port 8016 &
python bench_pocket.py --base-url http://127.0.0.1:8016 --voice alba \
  --wav-out data/wavs-cpu --json-out results/pocket-cpu.json
python bench_pocket.py --base-url http://127.0.0.1:8016 \
  --voice hf://kyutai/tts-voices/<sample>.wav --max-clips 1 \
  --json-out results/pocket-clone.json
```

## Results

Host: 24-thread x86 CPU, RTX 4090 24 GB. `alba` voice (pre-made), same 3
agent-domain texts as the other TTS spikes. Pocket streams chunks as
generated, so TTFA is real first-chunk latency.

| Runtime | Concurrency | OK | req/s | RTF | TTFA p50 / p95 | E2E p50 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| CPU (24 threads) | 1 | 9/9 | 0.77 | 5.8× | 81 / 91 ms | 1127 ms |
| CPU (24 threads) | 2 | 9/9 | 0.77 | 5.8× | 1165 / 2421 ms | 2699 ms |
| CPU (24 threads) | 4 | 9/9 | 0.77 | 5.8× | 3913 / 4783 ms | 5031 ms |
| CPU voice-clone (1 clip) | 1 | 1/1 | 2.41 | 5.6× | 56 ms | 415 ms |
| GPU (spot-check, 3 clips) | 1 | 3/3 | 2.41 | 18.6× | 19 / 19 ms | 365 ms |

Raw JSON under `results/`. req/s is flat: the model is documented NOT
thread-safe, so the spike server serializes synthesis (scale via replicas).

WER spot-check (independent Cohere-2.0 CPU ASR): 0.00% / 0.00% / 2.13%
(casing/punctuation only: "Voice Assistant", "summarize/summarise").

Key findings:

* **True streaming with 81 ms TTFA on CPU** — the only candidate that can
  speak before the sentence is done. RTF 5.8× on host CPU, no GPU needed.
* Voice cloning works from an `hf://` prompt (56 ms TTFA on 1 clip);
  pre-made catalog covers the demo's fixed-speaker need.
* Lock-serialized like Libra: c2/c4 queue behind the lock (TTFA grows
  linearly, throughput flat).
* GPU spot-check: 19 ms TTFA / 18.6× RTF (~3× over CPU on the 4090) after
  moving chunks to host in the spike server (stock code assumes CPU
  tensors); ~2.4 GB VRAM.
* Gaps: official weights are en/fr/de/es/it/pt only (no CJK); gated
  weights + prohibited-use clause to clear before any deploy.

## Multilingual voice samples

Same 4 EN + 4 DE phrases as the other TTS spikes (see `spikes/README.md`),
`alba` voice (shared across both language packs). English clips come from
the english model, German clips from the german model — both CPU.

| # | English | Deutsch | EN 🔊 | DE 🔊 |
| --- | --- | --- | --- | --- |
| greeting | Good evening! Your table for two is ready. | Guten Abend! Ihr Tisch für zwei ist bereit. | [2.6 s](results/voices/pocket-en-cpu/en-greeting.wav) | [3.2 s](results/voices/pocket-de-cpu/de-greeting.wav) |
| price | The total is $42.50, due at half past six. | Der Gesamtbetrag ist 42,50 Euro, fällig um halb sieben. | [3.9 s](results/voices/pocket-en-cpu/en-price.wav) | [6.2 s](results/voices/pocket-de-cpu/de-price.wav) |
| nameday | Doctor Müller will see you on Friday, March 14th. | Frau Doktor Müller empfängt Sie am Freitag, dem 14. März. | [2.6 s](results/voices/pocket-en-cpu/en-nameday.wav) | [3.6 s](results/voices/pocket-de-cpu/de-nameday.wav) |
| request | Excuse me, could you speak a little more slowly, please? | Entschuldigen Sie, könnten Sie bitte etwas langsamer sprechen? | [3.0 s](results/voices/pocket-en-cpu/en-request.wav) | [3.2 s](results/voices/pocket-de-cpu/de-request.wav) |

## Follow-ups

- Language gap: official weights cover en/fr/de/es/it/pt only (no CJK);
  community models (cs/hi/ko/fa/id/et/cy/pl) out of scope here.
- Gated weights + prohibited-use clause: fine for eval, flag before any deploy.
