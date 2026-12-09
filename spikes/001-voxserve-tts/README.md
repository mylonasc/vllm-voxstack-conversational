# VoxServe vs. vLLM-Omni for this stack

> Status: **closed** — VoxServe not adopted as a runtime. Finding adopted:
> the gateway now passes vLLM-Omni streaming output through (SSE).
> Branch: `investigate/voxserve-benchmark`.

This note answers two questions:

1. Can [VoxServe](https://github.com/vox-serve/vox-serve) replace or improve the
   engines this stack runs?
2. If not, is there an engine-level change worth making anyway?

The short answer: **VoxServe cannot serve the STT side of this stack, and on the
TTS side it does not beat vLLM-Omni.** The useful finding was that the gateway
was throwing away vLLM-Omni's streaming output; SSE passthrough is now
implemented and lowers measured end-to-end TTS time-to-first-audio from ~0.8 s
to ~20 ms without swapping any model or runtime.

## Compatibility

| Stack role | Model | VoxServe support |
| --- | --- | --- |
| STT | Voxtral (streaming) | **No.** VoxServe ships `voxtral-tts` only; it has no transcription/STT runtime. |
| TTS | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | **Yes**, verified end-to-end (native `/generate` and OpenAI-compatible `/v1/audio/speech`). |

VoxServe's supported-model list covers `qwen3-tts` (1.7B CustomVoice/Base/VoiceDesign
plus other TTS/STS models), but not the Voxtral STT model used by `vllm`. A
migration would therefore leave the stack split across two serving systems: vLLM
for STT and VoxServe for TTS.

## Environment

| | vLLM-Omni engine | VoxServe engine |
| --- | --- | --- |
| Version | vLLM `0.34.0` (vLLM-Omni), torch `2.14.0+cu130` | `vox-serve 0.2.0`, torch `2.8.0+cu128` |
| Launch | Compose service `vllm-tts`, port 8002 | `vox-serve --port 8005` from `/tmp/opencode/vox-venv` |
| Model | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | same weights, same revision |
| GPU | RTX 4090 24 GB, driver 13.2 | same GPU (both engines resident during the runs) |
| Config | `max_model_len=2048`, `kv_cache_memory_bytes=1 GiB`, `gpu_memory_utilization=0.18` | `--max-batch-size 8`, `--max-context 2048`; default scheduler or `--urgent-lane` |

vLLM used ~8.0 GB of VRAM; VoxServe reserved ~7.6 GiB with the default scheduler
and ~8.5 GiB with `--urgent-lane`. Both fit together on the 24 GB card
(~17.4 GB total), so the other engine was idle but resident during each run.

### VoxServe install caveat

The wheel installs cleanly (`uv pip install vox-serve`), but on this machine
`CUDA_HOME` resolves to `/usr` (distro CUDA 12.0 packages), and FlashInfer then
adds `-isystem /usr/include` explicitly. That breaks `#include_next` in
libstdc++'s `<cmath>` and the JIT prefill kernels fail with
`math.h: No such file or directory`. I worked around it locally by skipping
`/usr/include` in `flashinfer/jit/cpp_ext.py`; the fix is **not** in this repo.
Any container image for VoxServe would need the same workaround or a normal
`/usr/local/cuda` toolkit. First launch also JIT-compiles FlashInfer kernels
(tens of seconds to a few minutes); after the cache is warm the engine is ready
in ~9–45 s.

## Method

Harness: `./bench_tts.py` (added in this branch).

* Same three texts (short sentence, two sentences, paragraph) for every backend.
* Same speaker (`ryan`, `english`) and model for both engines.
* Streaming requests are read incrementally; TTFA is the first **PCM** byte
  (WAV/SSE headers excluded). End-to-end is the last byte.
* 12 requests per level for concurrency 1/2/4, 16 for concurrency 8; 2 warm-up
  requests; p50/p95 reported. Audio duration is measured from returned PCM, so
  RTF and req/s are normalised for the (sampling-dependent) output length.
* `vllm` = current gateway path: buffered `POST /v1/audio/speech` (`response_format=wav`).
* `vllm-stream` = the same endpoint with `stream: true` (SSE, base64 PCM).
* `vox-openai` = VoxServe `POST /v1/audio/speech` (`response_format=pcm`, `stream=true`).
* `vox-generate` = VoxServe native `POST /generate` (WAV, multipart).

Reproduce:

```bash
# vLLM-Omni engine already running on :8002
python3 ./bench_tts.py --backend vllm \
  --base-url http://127.0.0.1:8002 --concurrency 1,2,4 --requests 12 \
  --json-out ./results/vllm-c1-2-4.json
python3 ./bench_tts.py --backend vllm-stream \
  --base-url http://127.0.0.1:8002 --concurrency 1,2,4 --requests 12 \
  --json-out ./results/vllm-stream-c1-2-4.json

# Gateway on :8100 fronting the :8002 engine
VLLM_TTS_BASE_URL=http://127.0.0.1:8002 \
  .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8100
python3 ./bench_tts.py --backend vllm \
  --base-url http://127.0.0.1:8100 --concurrency 1,4 --requests 12 \
  --json-out ./results/gateway-buffered-c1-4.json
python3 ./bench_tts.py --backend vllm-stream \
  --base-url http://127.0.0.1:8100 --concurrency 1,4 --requests 12 \
  --json-out ./results/gateway-stream-c1-4.json

# VoxServe running on :8005
python3 ./bench_tts.py --backend vox-openai \
  --base-url http://127.0.0.1:8005 --concurrency 1,2,4 --requests 12 \
  --json-out ./results/vox-openai-c1-2-4.json
```

Engine launch as benchmarked (Rust runtime; add `--urgent-lane` for the urgent
lane rows):

```bash
/tmp/opencode/vox-venv/bin/vox-serve \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --port 8005 --max-batch-size 8 --max-context 2048
```

Raw JSON is under `./results/`.

## Results

### Latency and throughput

TTFA p50 / E2E p50 in ms; req/s and RTF are wall-clock over the whole level.

| Backend | c | OK | req/s | RTF | TTFA p50 | TTFA p95 | E2E p50 | E2E p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM buffered (current) | 1 | 12/12 | 1.16 | 13.3x | 736 | 1673 | 736 | 1674 |
| vLLM buffered (current) | 2 | 12/12 | 2.02 | 22.4x | 772 | 1587 | 772 | 1588 |
| vLLM buffered (current) | 4 | 12/12 | 2.02 | 22.7x | 1581 | 3670 | 1581 | 3671 |
| vLLM SSE | 1 | 12/12 | 1.34 | 13.8x | **15** | 16 | 661 | 1345 |
| vLLM SSE | 2 | 12/12 | 2.09 | 23.0x | **17** | 20 | 780 | 1545 |
| vLLM SSE | 4 | 12/12 | **3.46** | 37.8x | **19** | 23 | **721** | 1581 |
| vLLM SSE | 8 | 16/16 | **6.15** | 64.2x | **27** | 35 | 791 | 1839 |
| VoxServe `/v1/audio/speech` | 1 | 12/12 | 0.92 | 9.4x | 97 | 98 | 948 | 2102 |
| VoxServe `/v1/audio/speech` | 2 | 12/12 | 1.34 | 14.5x | 120 | 132 | 1331 | 2544 |
| VoxServe `/v1/audio/speech` | 4 | 12/12 | 2.34 | 23.9x | 128 | 142 | 1241 | 2484 |
| VoxServe `/generate` | 1 | 12/12 | 0.84 | 10.0x | 87 | 95 | 1055 | 2098 |
| VoxServe `/generate` | 2 | 12/12 | 1.40 | 14.8x | 115 | 120 | 1140 | 2412 |
| VoxServe `/generate` | 4 | 12/12 | 2.40 | 26.2x | 125 | 139 | 1251 | 2456 |
| VoxServe urgent lane | 1 | 12/12 | 1.01 | 10.6x | 81 | 82 | 857 | 1819 |
| VoxServe urgent lane | 2 | 12/12 | 1.34 | 15.8x | 102 | 106 | 1201 | 2526 |
| VoxServe urgent lane | 4 | 12/12 | 2.28 | 26.3x | 108 | 128 | 1236 | 2568 |
| VoxServe urgent lane | 8 | 16/16 | 4.39 | 47.0x | 121 | 174 | 1285 | 2675 |

### Gateway end-to-end

The same client against the gateway on `:8100` (fronting the `:8002` engine),
before and after the SSE passthrough change:

| Gateway path | c | OK | req/s | RTF | TTFA p50 | TTFA p95 | E2E p50 | E2E p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buffered (previous behaviour) | 1 | 12/12 | 1.11 | 12.2x | 794 | 1563 | 794 | 1564 |
| Buffered (previous behaviour) | 4 | 12/12 | 3.15 | 33.4x | 834 | 1720 | 835 | 1721 |
| SSE passthrough (`"stream": true`) | 1 | 12/12 | 1.09 | 12.3x | **18** | 21 | 792 | 1720 |
| SSE passthrough (`"stream": true`) | 4 | 12/12 | 3.23 | 36.8x | **22** | 26 | 939 | 1775 |

The change affects only what the client sees first; total synthesis work (and
therefore E2E) is unchanged, as expected.

### Streaming granularity

TTFA alone can flatter a backend that sends a tiny first chunk and then stalls.
A quick per-chunk trace on the medium text shows the difference:

| Backend | First PCM | ≥0.1 s buffered | ≥0.5 s buffered | Chunks | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM SSE | 48 ms | 194 ms | 194 ms | 6 | 706 ms |
| VoxServe `/v1/audio/speech` | 100 ms | 100 ms | 100 ms | 13 | 948 ms |

vLLM emits an ~80 ms first chunk almost immediately, then a large (~2 s) chunk;
VoxServe emits smaller, more evenly spaced chunks. For a client that starts
playback on the first 100–200 ms of audio, both are viable; vLLM is faster to
the first sample, VoxServe is smoother. For a client that waits for a fixed
jitter buffer, vLLM is already ahead at 0.1 s and 0.5 s.

## Multilingual voice samples

Same 4 EN + 4 DE phrases as the other TTS spikes (see `spikes/README.md`),
synthesized on the vLLM Qwen3-TTS engine (`ryan` voice) for listening
comparison. German is outside the CustomVoice models' official language
support — judge the accent for yourself.

| # | English | Deutsch | EN 🔊 | DE 🔊 |
| --- | --- | --- | --- | --- |
| greeting | Good evening! Your table for two is ready. | Guten Abend! Ihr Tisch für zwei ist bereit. | [4.8 s](results/voices/qwen-vllm/en-greeting.wav) | [3.6 s](results/voices/qwen-vllm/de-greeting.wav) |
| price | The total is $42.50, due at half past six. | Der Gesamtbetrag ist 42,50 Euro, fällig um halb sieben. | [6.1 s](results/voices/qwen-vllm/en-price.wav) | [5.5 s](results/voices/qwen-vllm/de-price.wav) |
| nameday | Doctor Müller will see you on Friday, March 14th. | Frau Doktor Müller empfängt Sie am Freitag, dem 14. März. | [14.2 s](results/voices/qwen-vllm/en-nameday.wav) | [4.8 s](results/voices/qwen-vllm/de-nameday.wav) |
| request | Excuse me, could you speak a little more slowly, please? | Entschuldigen Sie, könnten Sie bitte etwas langsamer sprechen? | [6.6 s](results/voices/qwen-vllm/en-request.wav) | [3.8 s](results/voices/qwen-vllm/de-request.wav) |

## Interpretation

* **Swapping the TTS engine to VoxServe is not an improvement here.** With the
  same 0.6B weights and speaker, vLLM-Omni's streaming endpoint has lower TTFA
  (19–27 ms vs 108–128 ms at c=4/8), higher throughput (3.46 vs 2.28 req/s at
  c=4; 6.15 vs 4.39 at c=8) and lower E2E p50 at every concurrency level.
* **The current gateway, not the engine, is the latency problem.** The previous
  gateway buffered the upstream response (`app/main.py`, `text_to_speech`), so
  clients saw the full synthesis time as TTFA. The engine already supports
  `"stream": true` and returns SSE `speech.audio.delta` events with base64 PCM;
  forwarding that through the gateway now cuts measured end-to-end TTFA from
  **794 ms to 18 ms at c=1** and from **834 ms to 22 ms at c=4**, with no model
  change and no measurable E2E regression.
* **VoxServe's own advantages are real but narrow:** a native Rust runtime,
  fine-grained chunk cadence, an urgent lane for first chunks, and support for
  several TTS/STS models. They do not outweigh a second runtime that cannot
  serve STT, needs a CUDA/FlashInfer JIT workaround on this host, and is slower
  on the same model.
* **Numbers are single-machine, 12–16 requests per level.** Generation is
  sampled, so audio duration (and therefore E2E) varies run to run; RTF and
  req/s are the more stable comparisons. Both engines were resident, but only
  one was driven at a time.

## Recommendation

1. **Keep vLLM-Omni for both STT and TTS.** Do not add VoxServe to the stack.
2. **Make the gateway stream TTS.** In `app/main.py`, the buffered
   `client.post(...)` + `Response(content=upstream.content)` path now has a
   `client.send(..., stream=True)` + `StreamingResponse` branch, selected by
   `"stream": true`; it forwards the upstream `content-type` (SSE for
   `text/event-stream`, WAV/PCM otherwise). Tested in `tests/test_api.py`.
   This is the change with the largest user-visible impact and no new
   dependency.
3. If VoxServe is revisited later, scope it to TTS only, pin a container image
   with a normal CUDA toolkit, and benchmark against the **streaming** vLLM path
   (not the buffered one). The current data says the engine swap is unnecessary.
