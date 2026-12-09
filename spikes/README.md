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

## Cross-spike comparison

Same host throughout (RTX 4090 24 GB, 24-thread x86 CPU) unless noted.
Numbers are the c=1 operating point unless stated; per-spike READMEs hold
the full concurrency sweeps, method details and raw JSON.

`~` = observed once during the runs but not part of a committed results
file; `n/m` = not measured; `n/a` = not applicable to the architecture.
WER/CER come from **different eval sets per spike** (see footnotes) — compare
trends, not decimals.

### Speech-to-text

| Model | Params | License | GPU run | CPU run | Streaming? | RTF (GPU / CPU) | Time-to-first | VRAM / RAM | Load / init | WER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Voxtral Mini 4B Realtime (incumbent, 002) | ~4B | Apache-2.0 | vLLM realtime WS | — | yes (WS; partials not timed) | 4.6× / — | n/m (E2E p50 1993 ms) | n/m | ~75 s to ready (observed once) | 39.0% overall; 8.2% en+de¹ |
| Cohere Transcribe 2.0 (002) | 2B | Apache-2.0 | vLLM (`cohere-asr-v2` image) | GGUF Q8_0, 16 threads | no (batch) | 103–200× / 7.7× | n/a, batch (E2E p50 77 ms) | ~14 GB / RSS ~2.6 GB | ~1–2 min server start | **3.33%** overall; 3.2% en+de¹ |
| Granite TurboCTC 470M (004) | 470M | Apache-2.0 | Transformers fp16 | Transformers fp32 | DIY block-chunk only | 131× / 40× | 8 ms first partial, GPU in-process proxy (batch path n/a) | ~1 GB / n/m | n/m | 10.5% overall; 6.9% en, 2.7% de, ja CER 4.5%² |
| Qwen3-ASR 1.7B (005) | 1.7B | Apache-2.0 | Transformers bf16 | — | weights unify streaming/offline; streaming untested | 25× / — | n/a, batch (E2E p50 1128 ms) | n/m | n/m | 7.8% overall; 6.6% en, **1.6%** de, ja CER **2.9%**² |
| Qwen3-ASR 0.6B, Transformers (005) | 0.6B | Apache-2.0 | Transformers bf16 | Transformers fp32, c1 | same as 1.7B | 25× / 5.6× | n/a, batch (E2E p50 1006 ms) | n/m | n/m | 12.0% overall; 8.8% en, 4.6% de, ja CER 6.5%² |
| Qwen3-ASR 0.6B, vLLM-Omni (005) | 0.6B | Apache-2.0 | `vllm serve` in stack image | — | same as above | **114×** / — | n/a, batch (E2E p50 146 ms) | ≤7 GB (util 0.3 cap) | n/m | 11.6% overall; 7.8% en, 4.6% de, ja CER 8.2%² |
| Nemotron streaming 0.6B (007) | 0.6B | NVIDIA OML ⚠️ | Transformers streaming path | Transformers fp32 | **yes, cache-aware** | 8/21/43× @160/560/1120 ms chunks; CPU 6.7× | **19–24 ms GPU / 75 ms CPU first partial** | ~2.7 GB / n/m | n/m (first run dominated by weight download) | 7.5–9.1% en³ |

¹ 42 FLEURS clips, en/de/el. Greek unsupported by Voxtral (101.8% there).
² 42 FLEURS clips, en/de/ja. ³ 14 English FLEURS clips only (model is English-only).

### Text-to-speech

| Model | Params | License | GPU run | CPU run | Streaming? | RTF | Time-to-first-audio | VRAM | Load / init | Quality | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-TTS 0.6B CustomVoice, vLLM buffered (incumbent, 001) | 0.6B talker (0.9B w/ codec) | Apache-2.0 | vLLM-Omni | — | no (buffered WAV) | 13–23× | TTFA = E2E ≈ 736 ms | ~8 GB | n/m | n/a (latency comparison; parity by ear) | [samples](001-voxserve-tts/README.md#multilingual-voice-samples) |
| Qwen3-TTS 0.6B, vLLM SSE (001) | same | Apache-2.0 | vLLM-Omni `stream:true` | — | yes (SSE PCM frames) | 14–64× | **15–27 ms** (first ~80 ms chunk) | ~8 GB | n/m | same as above | same wavs (SSE changes delivery, not audio) |
| VoxServe, same 0.6B weights (001) | same | Apache-2.0 | `vox-serve` native + OpenAI endpoints | — | yes | 9–47× | 81–174 ms (even chunks) | 7.6–8.5 GiB | JIT kernels on first launch (tens of s–min); ~9–45 s warm | n/a (rejected: no STT, no TTS win) | n/a (engine removed; same weights as vLLM rows) |
| Libra-TTS (003) | 0.3B talker + 114M codec | Apache-2.0 | PyTorch CUDA graphs, lock-serialized | ONNX, 16 threads | no (batch synth; SSE is delivery chunking) | 12.5× / 1–2× | TTFA = E2E ≈ 744 ms / 7.3 s | ~3 GB / n/m | ~20 s cold (download+compile, observed once) | WER spot-check 0/0/2.1%⁴ | [samples](003-libra-tts/README.md#multilingual-voice-samples) |
| Pocket TTS (006) | 100M | CC-BY-4.0, gated weights | PyTorch (`.to("cuda")`, host-copy fix) | PyTorch CPU | **yes, true token streaming** | 18.6× / 5.8× | **19 ms / 81 ms** | ~2.4 GB tot. / n/m (100M params) | ~4 s load + ~1 s/voice (observed once) | WER spot-check 0/0/2.1%⁴ | [samples](006-pocket-tts/README.md#multilingual-voice-samples) |

⁴ 3 agent-domain texts re-transcribed by an independent Cohere-2.0 CPU ASR pass; diffs are casing/punctuation only.

### Fixed multilingual TTS phrase set

Every TTS spike synthesizes the same 4 EN + 4 DE phrases (short, TTS-diagnostic:
greetings, digits/currency, proper nouns, polite requests) so voices can be
compared across engines. Per-spike tables above link the resulting wavs.

| ID | English | Deutsch |
| --- | --- | --- |
| greeting | Good evening! Your table for two is ready. | Guten Abend! Ihr Tisch für zwei ist bereit. |
| price | The total is $42.50, due at half past six. | Der Gesamtbetrag ist 42,50 Euro, fällig um halb sieben. |
| nameday | Doctor Müller will see you on Friday, March 14th. | Frau Doktor Müller empfängt Sie am Freitag, dem 14. März. |
| request | Excuse me, could you speak a little more slowly, please? | Entschuldigen Sie, könnten Sie bitte etwas langsamer sprechen? |

### What was not measured (gaps for future spikes)

* **Init/startup time** systematically (cold load, first-token compile, voice-state build) — only 001 (JIT), 002 (~1–2 min) and 003 (~20 s cold) have notes.
* **CPU RAM footprints** except the Cohere GGUF (~2.6 GB RSS) — relevant for no-GPU tiers.
* **Time-to-first-partial for Voxtral realtime** (deltas were collected, never timed) and for Qwen3-ASR streaming mode (weights support it; only batch measured).
* **TTS quality beyond a 3-text spot-check** (no leaderboard-style WER for 001/003/006 beyond the spot-checks).
