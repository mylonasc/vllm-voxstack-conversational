# Spike 004 — Benchmark ibm-granite/granite-speech-5.0-470m-turboctc (issue #5)

> Status: **open** (measuring) · Branch: `spike/004-granite-stt`

## Question

Can [Granite Speech 5.0 TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
(470M, Apache-2.0, CTC greedy) serve as the stack's STT — batch and/or
block-chunked streaming — at lower cost than Voxtral?

## Serving story

Transformers-only (`AutoModelForCTC`, greedy decode); no official server.
This spike wraps it in a minimal OpenAI `POST /v1/audio/transcriptions`
contract (`server.py`, stdlib, no auth) that `app/adapters/granite.py`
(`GraniteCTCSTT`) speaks. Streaming story evaluated as block-chunked
prefix decoding (`bench_granite.py --chunked`): 2 s blocks, time to first
partial + prefix-final WER.

## Method

Eval set: FLEURS en/de/ja (12 short + 2 long-form each, 42 clips, 570 s),
built by `fetch_eval.py` (en/de wavs reused from spike 002, ja_jp downloaded).
References are FLEURS `raw_transcription`; WER for en/de, CER for ja.

```bash
python fetch_eval.py
python server.py --device cuda --port 8010 &
python bench_granite.py --base-url http://127.0.0.1:8010 \
  --concurrency 1,4 --json-out results/granite-cuda.json
python server.py --device cpu --dtype float32 --port 8011 &
python bench_granite.py --base-url http://127.0.0.1:8011 \
  --concurrency 1,4 --json-out results/granite-cpu.json
python bench_granite.py --chunked --device cuda \
  --json-out results/granite-chunked.json
```

## Results

Host: RTX 4090 24 GB, 24 CPU threads. Eval set: 42 FLEURS clips (en/de/ja),
570 s audio. GPU run: fp16, ~0.95 GB VRAM. CPU run: fp32, 470M params.

| Runtime | Concurrency | OK | req/s | RTF | Latency p50 / p95 | en WER | de WER | ja CER |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| CUDA fp16 | 1,4 | 84/84 | 9.6 | 131× | 162 / 357 ms | 6.90% | 2.73% | 4.52% |
| CPU fp32 | 1,4 | 84/84 | 2.9 | 40× | 653 / 1390 ms | 6.90% | 2.73% | 4.52% |

(CPU/GPU transcribe identically — greedy CTC is deterministic; `[c=1]` and
`[c=4]` levels merged above, both 42/42. Overall WER 10.5% is dominated by
Japanese word-tokenization; overall CER 2.08%.)

Block-chunked streaming proxy (2 s blocks, in-process prefix decode):

| Device | Time to first partial p50 / p95 | Full-decode overall WER / CER |
| --- | --- | --- |
| CUDA | 8 / 15 ms | 10.54% / 2.08% |

Raw JSON under `results/`.

Key findings:

* Fastest STT measured here by far: 131× realtime on GPU, 40× on CPU, at
  ~1 GB VRAM (fp16). A 2 s-block partial decodes in ~8 ms on GPU.
* Accuracy lands between Voxtral (8.2% en+de) and Cohere (3.2% en+de):
  6.9% en / 2.7% de. Japanese CER 4.5% is strong for the size.
* Streaming story is DIY: prefix/block decoding works (CTC, no autoregression),
  but word timestamps need audio.cpp and partial-stability logic is future work.

## Follow-ups

- Word timestamps via audio.cpp (adapter currently reports no support).
- Streaming beyond prefix-decoding: block-attention streaming harness.
- Nemotron (#4) and Qwen3-ASR (#6) head-to-head on the same clips.
