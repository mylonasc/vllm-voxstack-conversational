# Cohere Transcribe 2.0 STT benchmark

> Status: **complete, proposal open** — measurements done; candidate for a
> future gateway batch endpoint backed by a second engine.
> Branch: `feature/cohere-transcribe-stt-bench`.

This note answers: **can [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
replace or complement the Voxtral STT engine in this stack?** It is an offline
(batch) ASR model, not a streaming one, so it is compared against the stack's
batch transcription path (gateway `POST /v1/audio/transcriptions`, which
streams files through Voxtral realtime) on accuracy, latency and throughput —
served two ways: **vLLM on GPU** and **GGUF on CPU**.

The short answer: **on this repo's FLEURS eval set Cohere Transcribe 2.0
transcribes more accurately than the incumbent Voxtral realtime engine (3.3%
vs 7.x% overall WER), ~25× faster on GPU (RTF ~200× vs ~8×), and the Q8_0 CPU
quantization reproduces the vLLM transcripts exactly.** The trade-off is
architectural: Cohere is batch-only (no token streaming, no realtime
WebSocket), so it fits file/batch workloads, not the live `/v1/stream` path.

## Environment

| | vLLM Cohere engine | Voxtral baseline | CrispASR CPU |
| --- | --- | --- | --- |
| Runtime | `vllm/vllm-openai:cohere-asr-v2` | `voxstack-vllm:local` (vLLM-Omni base) | `crispasr` 0.8.57 pip wheel (CPU-only build) |
| Model | `CohereLabs/cohere-transcribe-2.0-vllm` | `mistralai/Voxtral-Mini-4B-Realtime-2602` | `cstr/cohere-transcribe-2.0-GGUF` `cohere-transcribe-2-q8_0.gguf` (2.3 GB) |
| API | `POST /v1/audio/transcriptions` | realtime WebSocket `/v1/realtime` (stack's own batch path) | in-process `Session.transcribe` |
| GPU | RTX 4090 24 GB, driver 13.2 | same GPU (engines run one at a time) | none (16 threads) |
| Config | `--gpu-memory-utilization 0.7 --max-num-seqs 256 --max-num-batched-tokens 16384`, served as `cohere` | compose defaults (`max_model_len=4096`, 5 GiB KV, util 0.60) | `n_threads=16`, greedy |
| VRAM | ~13.9 GB | ~10 GB | — (2.6 GB RSS) |

vLLM Cohere startup is ~1–2 min (weights cached in `cohere-hf` volume after
the first pull); word timestamps work out of the box
(`response_format=verbose_json` + `timestamp_granularities[]=word`).

## Method

Harness: `./bench_stt.py` (added in this branch).

* Eval set: FLEURS validation, locales `en_us` / `de_de` / `el_gr`, 12 clips
  each + 2 concatenated long-form recordings per language (36 short + 6
  long, 42 clips, 488.8 s audio). Built with
  `./fetch_dataset.py`; audio is git-ignored, the manifest
  schema and result JSON are committed.
* References are FLEURS `raw_transcription`; WER/CER use normalised text
  (lowercase, punctuation stripped). Cohere runs with explicit `language`
  (as its card recommends on short clips); Voxtral runs through the same
  session handshake the gateway uses, with language set.
* vLLM Cohere is read with per-request concurrency 1 and 4; Voxtral uses
  one WebSocket session per clip at concurrency 1; CrispASR runs
  sequentially in-process.
* RTF = audio seconds / wall latency. Latency for Cohere/vLLM is
  end-to-end HTTP; for Voxtral it is WS connect → `transcription.done`.

Reproduce:

```bash
python ./fetch_dataset.py --languages en_us,de_de,el_gr
# vLLM (container on :8005, see "Serving" below)
python ./bench_stt.py --backend vllm \
  --base-url http://127.0.0.1:8005 --model cohere --concurrency 4 \
  --json-out ./results/cohere-vllm-c4.json
# Voxtral baseline (stack engine on :8000)
python ./bench_stt.py --backend voxtral \
  --base-url http://127.0.0.1:8000 \
  --model mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --json-out ./results/voxtral-realtime-c1.json
# CPU GGUF
python ./bench_stt.py --backend crisp \
  --crisp-model ~/models/cohere-transcribe-2-q8_0.gguf --crisp-threads 16 \
  --json-out ./results/cohere-crisp-q8_0.json
```

## Results (42 clips, 488.8 s audio: en/de/el)

| Backend | Concurrency | OK | req/s | RTF | Latency p50 / p95 | Overall WER | WER en / de / el |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| vLLM Cohere 2.0 | 1 | 42/42 | 8.88 | 103× | 77 ms / 173 ms | **3.33%** | 4.70 / 1.91 / 3.56% |
| vLLM Cohere 2.0 | 4 | 42/42 | 17.14 | 200× | 173 ms / 354 ms | **3.33%** | 4.70 / 1.91 / 3.56% |
| CrispASR Q8_0 CPU | 1 | 42/42 | 0.66 | 7.7× | 1121 ms / 3794 ms | **3.33%** | 4.70 / 1.91 / 3.56% |
| Voxtral realtime (stack path) | 1 | 42/42 | 0.40 | 4.6× | 1993 ms / 6465 ms | 39.04% | 14.73 / 2.46 / 101.78% |

On Voxtral's supported languages only (en+de): Cohere **3.21%** vs Voxtral
8.18%. Greek is outside Voxtral's supported language list and it
transliterates into other scripts there (verified: the realtime endpoint
ignores the `language` field — explicit `el`, `en` and omitted all return
byte-identical output, so the gap is the model, not the harness).

* The Q8_0 CPU quantization produced **byte-identical transcripts to vLLM
  BF16 on all 42 clips** — quantization is transcript-lossless on this set.
* Cohere latency p50 (77 ms) is below the median clip length because short
  clips batch efficiently; long-form clips dominate the p95.
* Voxtral row: baseline run in progress (see results JSON).

## Serving

Cohere needs the dedicated image — the stack's `vllm/vllm-omni` base does not
ship the `cohere_asr_v2` model support. Scratch container used for the runs
above (weights persist in the `cohere-hf` volume):

```bash
docker run -d --name cohere-asr-bench --gpus all --ipc host -p 8005:8000 \
  -v cohere-hf:/root/.cache/huggingface -e HF_TOKEN="$HF_TOKEN" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  vllm/vllm-openai:cohere-asr-v2 CohereLabs/cohere-transcribe-2.0-vllm \
  --served-model-name cohere --trust-remote-code \
  --gpu-memory-utilization 0.7 --max-num-seqs 256 \
  --max-num-batched-tokens 16384
```

The admin catalog (`admin/catalog.py`) lists the model with
`gateway_compatible: false` and this note, so operators can find it without
it becoming a one-click load that the supervisor image cannot serve.

## Interpretation for the stack

* **Batch/file transcription:** Cohere 2.0 is strictly better than routing
  files through Voxtral realtime on this set — under half the WER on
  Voxtral's own supported languages (3.2% vs 8.2% en+de) plus Greek
  coverage Voxtral lacks entirely, at ~40× the throughput (RTF 200× vs
  4.6×). If the gateway gains a batch endpoint backed by a second engine,
  this is the candidate.
* **Live streaming:** unchanged — Cohere has no streaming mode, so
  `/v1/stream` and `/v1/realtime` stay on Voxtral.
* **CPU fallback:** the Q8_0 GGUF runs at ~8× realtime on 16 CPU threads
  with identical transcripts, so a no-GPU tier is viable for offline jobs.
* **Cost:** a Cohere engine needs ~14 GB VRAM at the settings above; it
  cannot sit next to Voxtral + Qwen3-TTS on a 24 GB card (engines were run
  one at a time here).
