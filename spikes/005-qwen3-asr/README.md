# Spike 005 — Benchmark Qwen/Qwen3-ASR (issue #6)

> Status: **open** (measuring) · Branch: `spike/005-qwen3-asr`

## Question

Can [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) (1.7B +
0.6B sibling, Apache-2.0) serve as the stack's STT — and does its
vLLM-Omni servability make gateway integration nearly free?

## Serving story

Two paths measured:

1. **Transformers** (`AutoModelForMultimodalLM` + `apply_transcription_request`,
   greedy) wrapped in a minimal OpenAI `POST /v1/audio/transcriptions`
   contract (`server.py`, stdlib, no auth) with optional `language`
   (ISO code → Qwen language name) and `prompt` (hotwords/context) fields,
   spoken by `app/adapters/qwen_asr.py` (`Qwen3ASRSTT`, constructor-level
   default prompt).
2. **vLLM-Omni**: `Qwen3-ASR-0.6B-hf` loads in the stack's own
   `voxstack-vllm:local` image (vLLM-Omni 0.34) with plain
   `vllm serve ... --trust-remote-code` — same contract as the Cohere
   engine, so the existing `openai-transcriptions` adapter speaks it with
   no new code.

## Method

Eval set: spike 004's 42 FLEURS clips (en/de/ja). References are
`raw_transcription`; WER for en/de, CER for ja. Hotwords checked on a
targeted clip (`en_us-003`: "Lakkha Singh … bhajans").

```bash
python server.py --model-id <0.6B|1.7B> --device cuda --port 8012 &
python bench_qwen.py --manifest ../004-granite-stt/data/manifest.jsonl \
  --data-dir ../004-granite-stt/data --base-url http://127.0.0.1:8012 \
  --concurrency 1,4 --json-out results/qwen-06-cuda.json
# vLLM path (needs the omni image + weights volume):
docker run -d --gpus all --ipc host -p 8015:8000 ... \
  --entrypoint vllm voxstack-vllm:local serve Qwen/Qwen3-ASR-0.6B-hf \
  --trust-remote-code --gpu-memory-utilization 0.3 --served-model-name qwen3-asr
python bench_qwen.py --manifest ... --base-url http://127.0.0.1:8015 \
  --model qwen3-asr --concurrency 1,4 --json-out results/qwen-06-vllm.json
```

## Results

Host: RTX 4090 24 GB. Eval: 42 FLEURS clips (en/de/ja), 570 s audio.

| Model + runtime | Concurrency | OK | req/s | RTF | Latency p50 / p95 | en WER | de WER | ja CER |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0.6B Transformers CUDA | 1,4 | 84/84 | 1.86 | 25× | 1006 / 4642 ms | 8.78% | 4.64% | 6.50% |
| 0.6B vLLM-Omni GPU | 1,4 | 84/84 | 8.42 | 114× | 146 / 379 ms | 7.84% | 4.64% | 8.24% |
| 1.7B Transformers CUDA | 1,4 | 84/84 | 1.85 | 25× | 1128 / 4558 ms | 6.58% | 1.64% | 2.90% |
| 0.6B Transformers CPU (c1) | 1 | 42/42 | 0.41 | 5.6× | 1775 / 6071 ms | 8.78% | 3.83% | 6.73% |

Overall CER: 1.78% (1.7B) / 3.56% (0.6B CUDA) / 3.71% (0.6B vLLM).
Raw JSON under `results/`.

Hotwords check (`en_us-003`, "Lakkha Singh … bhajans", 0.6B server):
without prompt → *"Then, like a singer, to delete and singing the passions."*
(WER 70%); with `prompt="Vocabulary: Lakkha Singh, bhajans."` →
*"Then Lakkha Singh to delete and singing the bhajans."* — both rare terms
recovered.

Key findings:

* **vLLM-Omni serves Qwen3-ASR-0.6B out of the box** (plain `vllm serve`
  in the stack's own image, OpenAI transcriptions contract): 114× realtime
  at p50 146 ms — the cheapest gateway integration of any candidate (no new
  server, no new image).
* 1.7B is the accuracy pick: best German of all models measured (1.64%)
  and best Japanese CER (2.90%); English 6.58% trails Cohere (4.70%).
* Same-family bonus is real: Qwen3-ASR shares the Qwen3-Omni audio stack
  with our TTS engine.

## Follow-ups

- Qwen3-ForcedAligner-0.6B for word timestamps (11 languages).
- Streaming mode of the unified model (first-partial latency).
- torch.compile on/off on the Transformers path (vLLM path already graphs).
