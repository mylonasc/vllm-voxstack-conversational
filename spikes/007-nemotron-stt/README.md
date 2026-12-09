# Spike 007 — Benchmark nvidia/nemotron-speech-streaming-en-0.6b (issue #4)

> Status: **open** (measuring) · Branch: `spike/007-nemotron-stt`

## Question

Can [Nemotron streaming ASR](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
(600M, cache-aware FastConformer-RNNT, English-only) beat Voxtral on the
agent loop's latency-accuracy curve — and is its license acceptable?

**License verdict (read first):** NVIDIA Open Model License — the model card
states the model is *"ready for commercial/non-commercial use"*, but it is
**not OSI open-source**. Commercial use is permitted under NVIDIA's terms;
any adopt decision must cite the license explicitly. Ranked last in the
run order for this reason.

## Serving story

Transformers ≥5.13 (`AutoModelForRNNT`, offline + true streaming with
`set_num_lookahead_tokens` {0: 80, 1: 160, 6: 560, 13: 1120} ms). No
vLLM support (NeMo/RNNT), so integration cost is real. This spike wraps the
true streaming path (`TextIteratorStreamer` + chunked generator) in a
minimal OpenAI `POST /v1/audio/transcriptions` contract (`server.py`,
stdlib, no auth) with optional `chunk_ms`, spoken by
`app/adapters/nemotron.py` (`NemotronStreamingSTT`, constructor-level
default). The response carries `first_partial_ms` (server-measured).

CPU: the only published GGUF (`*.q8_0.gguf` in the repo) is missing the
`joint.out.bias` tensor crispasr's `nemotron` backend requires (explicit
backend works for load, transcribe fails) — so the CPU leg runs
Transformers fp32 instead. NeMo path out of scope (too heavy).

## Method

Eval: English FLEURS clips from spike 002 (12 short + 2 long-form, 14 clips;
the model is English-only). References are `raw_transcription`; WER.
Chunk operating points 160/560/1120 ms at concurrency 1,4; CPU at 560 ms.

```bash
python server.py --device cuda --port 8018 &
python bench_nemotron.py --manifest <002 manifest> --data-dir <002 data> \
  --language en --base-url http://127.0.0.1:8018 --chunk-ms 560 \
  --concurrency 1,4 --json-out results/nemotron-560.json
```

## Results

Host: RTX 4090 24 GB, 24 CPU threads. Eval: 14 English FLEURS clips
(12 short + 2 long). References are `raw_transcription`; WER.

| Chunk | Concurrency | OK | req/s | RTF | E2E p50 / p95 | First-partial p50 / p95 | en WER |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 160 ms | 1,4 | 28/28 | 0.80 | 8.1× | 2145 / 5326 ms | 21 / 35 ms | 7.52% |
| 560 ms | 1,4 | 28/28 | 2.07 | 21.0× | 748 / 2286 ms | 24 / 36 ms | 9.09% |
| 1120 ms | 1,4 | 28/28 | 4.20 | 42.6× | 354 / 1110 ms | 19 / 26 ms | 8.46% |
| CPU 560 ms | 1,4 | 28/28 | 0.35 | 6.7× | 2381 / 7407 ms | 75 / 79 ms | 9.09% |

Raw JSON under `results/`. VRAM ~4 GB (0.6B fp32-ish server).

Key findings:

* The latency-accuracy knob is real and cheap: first partial in ~20 ms
  at every setting; larger chunks raise throughput (8→21→43× RTF) with
  WER flat-ish on this small set (7.5–9.1%).
* English-only and still behind Cohere (4.70%) and Granite (6.90% en)
  on accuracy; the win would be partial latency, not final WER.
* Transformers streaming generate keeps request state on the model
  object and corrupts/hangs under concurrent requests
  (`_symbols_at_frame` / `_step_durations` AttributeErrors) — the spike
  server serializes with a lock; scale via replicas.
* CPU GGUF path is broken for the only published quant (missing
  `joint.out.bias` tensor vs crispasr's backend); CPU leg runs
  Transformers fp32 instead.

## Follow-ups

- Riva/NIM serving story for the gateway `/v1/realtime` path (the real
  integration cost).
- Multilingual sibling (`nemotron-3.5-asr-streaming-0.6b`, 40 locales) if
  English-only is a blocker.
