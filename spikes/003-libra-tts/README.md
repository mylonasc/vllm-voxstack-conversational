# Spike 003 — Benchmark Ekam/Libra-TTS (issue #2)

> Status: **open** (measuring) · Branch: `spike/003-libra-tts`

## Question

Can [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) (0.3B, Apache-2.0,
distilled from Qwen3-TTS-1.7B) replace or complement our Qwen3-TTS-0.6B engine —
on GPU with far less VRAM, or on CPU via ONNX?

## Serving story

Libra ships as a Python library (`libra-tts`, MLX/CUDA/ONNX backends) with no
server of its own. This spike wraps `LibraTTS.synthesize` in a minimal
OpenAI-compatible SSE endpoint (`server.py`, stdlib only, no auth — spike
grade) that `app/adapters/libra.py` (`LibraTTSAdapter`) speaks:

`POST /v1/audio/speech` → SSE `data: {"audio": "<base64 pcm16>",
"sample_rate": 24000}` frames → `data: [DONE]` (or a WAV body when
`stream: false`). 8 fixed voices, 12 styles, 16 languages.

## Method

`bench_libra.py` drives the SSE contract with the same three agent-domain
texts as spike 001 (short / medium / long, `nina` voice), at concurrency
1,2,4 (9 requests/level, 1 warmup). Metrics: time-to-first-audio frame,
end-to-end latency, generated-audio duration, RTF. Wavs are saved for a WER
spot-check (transcribed with an independent ASR pass).

```bash
python server.py --backend cuda --port 8005 &
python bench_libra.py --base-url http://127.0.0.1:8005 \
  --wav-out data/wavs-cuda --json-out results/libra-cuda.json
python server.py --backend onnx --port 8006 --threads 16 &
python bench_libra.py --base-url http://127.0.0.1:8006 \
  --wav-out data/wavs-onnx --json-out results/libra-onnx.json
```

## Results

Host: RTX 4090 24 GB, driver 13.2, 24 CPU threads. `nina` voice, 3 agent-domain
texts (short/medium/long). VRAM ~3 GB (torch CUDA + 0.3B talker + codec).

| Runtime | Concurrency | OK | req/s | RTF | TTFA p50 / p95 | E2E p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA, serialized (lock) | 1 | 9/9 | 1.26 | 12.5× | 744 / 1378 ms | 747 ms |
| CUDA, serialized (lock) | 2 | 9/9 | 1.25 | 12.5× | 1644 / 2116 ms | 1645 ms |
| CUDA, serialized (lock) | 4 | 9/9 | 1.27 | 12.6× | 2635 / 3530 ms | 2637 ms |
| ONNX CPU (16 threads) | 1 | 9/9 | 0.12 | 1.1× | 7279 / 16337 ms | 7281 ms |
| ONNX CPU (16 threads) | 2 | 9/9 | 0.15 | 1.5× | 10787 / 23461 ms | 10791 ms |
| ONNX CPU (16 threads) | 4 | 9/9 | 0.20 | 1.9× | 15373 / 34043 ms | 15377 ms |

Raw JSON under `results/` (`libra-cuda.json` shows the unlocked failure mode,
`libra-cuda-eager.json` the `compile=False` attempt, `libra-cuda-locked.json`
and `libra-onnx.json` the tables above).

WER spot-check (independent Cohere-2.0 CPU ASR pass over the generated wavs):
0.00% short, 0.00% medium, 2.13% long (long diffs are casing/punctuation only:
"Voice Assistant/demo", "summarize/summarise"). CUDA and ONNX transcripts
identical.

Key findings:

* **CUDA graphs are not thread-safe**: stock `LibraTTS` fails concurrent
  `synthesize()` calls with `cudaErrorStreamCapture*` errors
  (`results/libra-cuda.json`: 1/9 at c=2, 1/9 at c=4). `compile=False` does
  not help. A process-wide lock (`server.py`) fixes it: 9/9 at all levels,
  flat ~1.26 req/s — throughput scales via replicas, not threads.
* Batch synthesis ⇒ TTFA ≈ E2E: ~0.75 s for a short sentence on CUDA,
  ~7.3 s on ONNX CPU. No token streaming inside the talker; the SSE frames
  are delivery chunking.
* CPU path is real: 1.1–1.9× realtime on x86 host CPU, no GPU needed.
* vs our Qwen3-TTS-0.6B engine (spike 001): Libra is ~⅓ the weights at
  ~3 GB VRAM and matches its intelligibility on the spot-check; 16 voices
  are fixed + styled (no custom-voice cloning, no SSE token streaming).

## Multilingual voice samples

Same 4 EN + 4 DE phrases as the other TTS spikes (see `spikes/README.md`),
`nina` voice, CUDA and ONNX backends. The two backends produce
near-identical audio (byte-identical transcripts in the WER spot-check).

| # | English | Deutsch | CUDA EN / DE 🔊 | ONNX EN / DE 🔊 |
| --- | --- | --- | --- | --- |
| greeting | Good evening! Your table for two is ready. | Guten Abend! Ihr Tisch für zwei ist bereit. | [3.2 s](results/voices/libra-cuda/en-greeting.wav) / [3.5 s](results/voices/libra-cuda/de-greeting.wav) | [3.1 s](results/voices/libra-onnx/en-greeting.wav) / [3.3 s](results/voices/libra-onnx/de-greeting.wav) |
| price | The total is $42.50, due at half past six. | Der Gesamtbetrag ist 42,50 Euro, fällig um halb sieben. | [5.6 s](results/voices/libra-cuda/en-price.wav) / [6.0 s](results/voices/libra-cuda/de-price.wav) | [5.1 s](results/voices/libra-onnx/en-price.wav) / [5.8 s](results/voices/libra-onnx/de-price.wav) |
| nameday | Doctor Müller will see you on Friday, March 14th. | Frau Doktor Müller empfängt Sie am Freitag, dem 14. März. | [3.9 s](results/voices/libra-cuda/en-nameday.wav) / [5.1 s](results/voices/libra-cuda/de-nameday.wav) | [3.8 s](results/voices/libra-onnx/en-nameday.wav) / [5.1 s](results/voices/libra-onnx/de-nameday.wav) |
| request | Excuse me, could you speak a little more slowly, please? | Entschuldigen Sie, könnten Sie bitte etwas langsamer sprechen? | [3.8 s](results/voices/libra-cuda/en-request.wav) / [4.2 s](results/voices/libra-cuda/de-request.wav) | [3.6 s](results/voices/libra-onnx/en-request.wav) / [3.8 s](results/voices/libra-onnx/de-request.wav) |

## Follow-ups

- Gateway wiring (future deploy decision): point a TTS engine at this SSE
  contract; voice/style catalog mapping vs our 9 CustomVoice speakers.
- 6 extra languages over Qwen3-TTS (ar/hi/pa/bn/ur/id): quality spot-check.
- Custom-voice cloning is not offered (fixed 8 voices) — gap vs Qwen3-TTS.
