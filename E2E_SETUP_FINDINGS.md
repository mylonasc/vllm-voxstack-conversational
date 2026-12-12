# E2E setup findings — service orchestrator validation (Dec 2026)

Live sequential runs on a single RTX 4090 24 GB host (desktop + `docling-serve`
≈ 1.7 GB baseline). Matrix: `scripts/factory_e2e_matrix.py` (6 combos, every
STT/TTS family at least once). Test clip everywhere:
`spikes/006-pocket-tts/results/voices/pocket-en-cpu/en-greeting.wav`
(“Good evening. Your table for two is ready.”, 2.56 s).

## Results matrix

| Combo | STT | TTS | Result |
|---|---|---|---|
| C1 | Voxtral realtime (resident vLLM) | Qwen3-TTS 0.6B (resident vLLM-Omni) | ✅ full voice loop: sound in → STT → gpt-4o → 4.2 s spoken reply out (`/ws`) |
| C2 | Cohere Transcribe 2.0 (exclusive vLLM swap-in, :8021) | Libra-TTS (onnx CPU, :8005) | ✅ STT correct incl. word timestamps path; ✅ TTS 1.68 s audio |
| C3 | Granite TurboCTC (CPU, remapped :8022→8007) | Pocket-TTS (CPU, :8016) | ✅ STT correct; ✅ TTS 1.92 s audio |
| C4 | Qwen3-ASR 1.7B (CPU, :8012) | Qwen3-TTS 0.6B (resident) | ✅ STT correct |
| C5 | Nemotron streaming 0.6B (CPU, :8018) | Pocket-TTS | ✅ STT mostly correct, truncated tail (“…your table for two” — chunker artifact, CPU mode) |
| C6 | faster-whisper base (CPU, :8019) | Libra-TTS | ✅ STT correct |
| C4b | — | Qwen3-TTS **1.7B** | ❌ blocked: OOM next to the STT resident (see Memory). Standalone retry not yet run |

## Memory (the headline finding)

- STT resident (Voxtral 4B, `gpu 0.60`): **~15.6 GB** (`nvidia-smi`).
- TTS 0.6B fused single-stage (`gpu 0.18` + 1 GB KV): core holds **~6.1 GB** at init.
- Sum + system ≈ 23.4/24 GB. **The default 0.60/0.18 split co-runs only by
  allocator luck**: identical `compose up -d` boots sometimes yield
  `ready/ready` (11:25, and again after recovery) and sometimes TTS
  `torch.OutOfMemoryError` (35 MB free) in the loser. Once wedged by the
  failed 1.7B attempts, even the 0.6B would not start until a full
  `compose down` + fresh `up -d`.
- Qwen3-TTS **1.7B does not fit next to the STT resident** at all — not at
  defaults, not at `gpu 0.28 + 2 GB KV` (fast hard failure). Retry path:
  stop STT → load 1.7B alone → probe → restore 0.6B.
- CPU engines hold no VRAM (verified: granite/qwen3-asr/nemotron/pocket/
  faster-whisper/libra-onnx all probed while the vLLM pair was up, except
  where noted). Cohere swap-in requires the residents stopped (exclusive).
- Stale GPU holders to watch: a `timeout`-killed `docker run` client does
  **not** stop its container — always `docker rm -f` foreground runs.

## Cold starts (warm HF caches, sequential)

- vLLM STT Voxtral 4B: several minutes (compile + graphs); gateway `/ready`
  gates on it. TTS 0.6B similar scale, faster.
- Custom CPU engines: 1–4 min first boot incl. weight download
  (granite 470m, qwen3-asr 1.7B ≈ 3.5 GB, nemotron 0.6B, pocket, libra,
  faster-whisper base ≈ 145 MB); seconds on warm cache.
- Cohere dedicated vLLM: ~10 min first boot (4 GB weights + cold engine).

## Downloads (into the shared cache)

- `VOXSTACK_HF_CACHE` (default volume `voxstack-hf-cache`, mounted at
  `/cache/huggingface` in every custom engine + `HF_HOME`/`HF_HUB_CACHE`
  exported) dedupes re-runs: granite/pocket/libra/qwen3-asr/nemotron/cohere
  all fetched once, reused after rebuilds/restarts. vLLM pair keeps its
  compose `hf-cache` volume (already warm: Voxtral + Qwen3-TTS-0.6B).
- Gated repos (cohere-transcribe, pocket-tts) work with `HF_TOKEN` from
  `~/.cache/huggingface/stored_tokens`; API check returned HTTP 200 for all
  gated + public repos before downloading.

## Setup caveats — bugs found live, all fixed on `service-orch-dev`

1. **Missing `python-multipart` in all 4 STT images** — every custom STT
   engine crashed on boot (`Form requires python-multipart`). Invisible in
   CI because the repo venv already has it. Fixed in all STT Dockerfiles +
   regression test `tests/test_engine_dockerfiles.py`.
2. **Cohere Dockerfile CMD vs base `ENTRYPOINT ["vllm","serve"]`** — the old
   `CMD ["sh","-c","vllm serve …"]` was appended as entrypoint *args*;
   worse, running the raw base image serves `Qwen/Qwen3-0.6B`, not Cohere.
   Fixed: build `engines/cohere-transcribe/Dockerfile`, CMD as model +
   flags; always verify `/v1/models` shows the Cohere id.
3. **Cohere adapter ↔ server format gap** (open): `app/adapters/cohere.py`
   posts raw PCM (`audio/x-pcm`) but this server answers 400
   (`Invalid or unsupported audio file`) — it wants real WAV
   (`audio/wav`, spike-002 style). Live probe used WAV directly.
   The adapter needs a WAV-framing option for this runtime.
4. **Bogus warmup dummies**: granite/qwen3-asr/nemotron `warm()` posted raw
   bytes that fail RIFF parsing → permanent `warm-failed` → `/ready` 503.
   Fixed with a shared silent-WAV helper in each `server.py`.
   (faster-whisper already wrapped non-WAV via `_as_wav`.)
5. **Missing runtime deps found only at runtime**: granite needs
   `torchaudio`; nemotron needs `accelerate`; libra needs `onnxruntime`
   (onnx backend) **and** `cmake`+`build-essential` at build time, plus
   `python-multipart`. All added to the respective Dockerfiles.
6. **Libra warmup omitted `language`** (server requires it) → `warm-failed`.
   Fixed (`language="en"`); note TTS probes to libra must pass `language`.
7. **Per-engine device envs, not `DEVICE`**: no server reads a generic
   `DEVICE` — granite uses `GRANITE_DEVICE`/`GRANITE_DTYPE` (cpu *requires*
   `float32`), qwen3-asr `QWEN_ASR_{DEVICE,Dtype,MODEL_ID,PORT}`, nemotron
   `NEMOTRON_DEVICE`, pocket `POCKET_DEVICE`, libra `LIBRA_BACKEND`
   (`cuda|onnx`) + `LIBRA_THREADS`, faster-whisper `WHISPER_*`.
   `factory/catalog.py` now records the real vars; `docker_run_args` no
   longer invents `DEVICE`.
8. **Port conflicts**: `my_telebot` occupies 8007 (granite's canonical
   port). Solved without touching images: `VOXSTACK_PORT_<FAMILY>`
   (`factory/ports.py`, e.g. granite→8022 proven live; container port
   unchanged, `factory ports` shows effective mapping). Remapped engines
   still need a gateway `ENGINE_BASE_URLS` entry for the `/engines/*`
   proxy — gateway default otherwise dials the canonical port.
9. **Image naming**: catalog says `engines/<family>`, local builds were
   tagged `voxstack-<family>:local` — retagged manually per run.
   Future work: `VOXSTACK_IMAGE_<FAMILY>` override or `factory build`.
10. **Cohere model id**: server serves `CohereLabs/cohere-transcribe-2.0-vllm`;
    the adapter default `model="cohere"` 404s — pass the full id.

## Performance / quality notes (single clips, not benchmarks)

- Voxtral realtime, faster-whisper base, granite-turboctc, qwen3-asr-1.7B,
  cohere-2.0: all transcribed the greeting exactly
  (“Good evening. Your table for two is ready.”).
- Nemotron (CPU, `chunk_ms` default path): correct but truncated tail
  (“…your table for two”) — chunker artifact, needs a longer/boundary
  test before trusting short clips.
- Agent loop latency not measured (single 4.2 s reply observed end to end).
- No `/ready`-before-`warmup` lies seen on harness images after the warmup
  fixes; vLLM healthchecks behaved throughout.

## Recommendations for framework extensions

- Make the 0.60/0.18 VRAM split a validated profile, not a default:
  `factory plan` already models GPU classes — add an estimated-GB ledger
  per (model, settings) and refuse/queue over-subscribed combos with the
  same typed `engine_overloaded` + hint used for exclusive GPU.
- `factory up` should be the only way custom engines start (it now emits
  ports/volumes/shared-cache correctly); wire `DockerServiceManager.start`
  to fail closed when the image tag is missing with the exact
  `docker build -f …` command.
- Give every engine Dockerfile a boot-smoke CI job (import server +
  `/health` + `/ready`): findings 1, 4, 5 would all have been caught.
- Record `(repo, revision, quant, image)` per validated pairing in
  `engines/README.md` (per EPIC §4.6) — the cohere base-image drift
  (finding 2) shows why the image digest matters as much as the weights.
- Fix the cohere adapter WAV framing (finding 3) and re-probe through the
  adapter; add a nemotron short-clip regression (finding: truncation).
