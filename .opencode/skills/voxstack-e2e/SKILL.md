---
name: VoxStack E2E Setup and Debug
description: Set up, run, and debug VoxStack speech-stack end-to-end tests (engine images, compose stack, factory e2e matrix, GPU discipline). Use for any task that builds engine Docker images, starts engines or the compose stack, probes STT/TTS over HTTP, runs scripts/factory_e2e_matrix.py, or diagnoses GPU/VRAM/model-load failures.
---

# VoxStack E2E setup & debug

Source of truth for contracts: `docs/EPIC_INTERFACE_UNIFICATION.md`.
Evidenced findings log: `E2E_SETUP_FINDINGS.md` (read it before multi-engine work).
E2E harness: `scripts/factory_e2e_matrix.py` (plan-only default; `--live` runs one combo at a time).

## 0. Iron rules (violations caused every incident so far)

1. **Strictly sequential GPU work.** One engine build/run/probe at a time on the 24 GB card. Never start a second GPU consumer while one is loading. Stop each custom engine (`docker stop voxstack-<family>`) before the next.
2. **Never trust `docker run` exit paths for forensics** — always run custom engines with a stable `--name` and *without* `--rm` when debugging, or logs vanish with the container.
3. **A `timeout`-killed `docker run` client does NOT stop its container.** Always `docker rm -f <name>` afterwards, or a stray container keeps holding the GPU (this exact mistake cost a full confusion cycle).
4. **VLLM pair is fragile at default sizing** (STT ~15.6 GB + TTS-0.6B ~6.1 GB + system ≈ card limit). Identical `compose up -d` boots sometimes yield `ready/ready`, sometimes TTS OOM. If TTS fails after STT is ready: `compose down` (full, not `stop`) then fresh `up -d`. If still failing, test TTS with STT stopped to separate contention from corruption.
5. **Qwen3-TTS 1.7B does not fit next to the STT resident** (fails even at `gpu 0.28 + 2 GB KV`). Only attempt it with STT stopped.
6. **Always verify the served model id** (`GET /v1/models`) after starting a vLLM-family container — a wrong image/CMD silently serves a different model (Cohere incident: base image served `Qwen/Qwen3-0.6B`).

## 1. Environment preconditions

- NVIDIA GPU, docker with `--gpus` working: `docker run --rm --gpus all engines/pocket-tts python3 -c "import torch; print(torch.cuda.is_available())"` (pocket image is the lightest torch probe).
- HF access: token in `~/.cache/huggingface/stored_tokens` (user `mylonasc`) already reaches all gated repos (cohere, pocket, libra). Export it for containers: `export HF_TOKEN=$(python3 -c "import configparser; c=configparser.ConfigParser(); c.read('$HOME/.cache/huggingface/stored_tokens'); print(c['new-zaphod-rw']['hf_token'].strip())")`. Never print or commit it.
- `OPENAI_API_KEY` must be in the shell env for the agent leg (compose interpolates it; no `.env` file is required, see `deploy/.env.example`).
- No `.env` file exists by default — compose works on defaults + shell env.

## 2. Canonical workflows

### A. Full voice stack (C1: Voxtral STT + Qwen3-TTS + gateway + agent)

```bash
docker compose -f deploy/compose.yaml --project-name voxstral-services up -d
# wait: STT ready can take minutes (compile), TTS follows
curl -s http://127.0.0.1:8100/ready            # {"status":"ready",...}
curl -s http://127.0.0.1:8101/api/status | python3 -c "...supervisor phases..."
```

`--project-name voxstral-services` reuses the warm HF/model volumes. Any other
name starts with cold caches (multi-GB re-downloads). Tear down with
`compose down` (full cleanup) rather than `stop` when VRAM behavior is suspect.

### B. Factory e2e matrix (offline plan check, always safe)

```bash
PYTHONPATH=. python scripts/factory_e2e_matrix.py            # 6/6 plan-only, no docker/GPU
PYTHONPATH=. python -m factory ports                          # effective ports + overrides
PYTHONPATH=. python -m factory plan --stt <id> --tts <id>     # validate + ordered actions
```

### C. One custom engine, live (sequential!)

```bash
# 1. build (repo Dockerfile, never the upstream base image directly)
docker build -f engines/<family>/Dockerfile -t voxstack-<family>:local .
docker tag voxstack-<family>:local engines/<family>   # catalog image name
# 2. run via factory args (correct ports, shared cache, hub env)
PYTHONPATH=. python -c "
from factory.services import docker_run_args, describe_family
args = docker_run_args(describe_family('<family>'), device='cpu', extra_env={<ENGINE_ENV>})
"  # then insert -d, append -e HF_TOKEN, run; or use scripts/factory_e2e_matrix.py --live --only <name>
# 3. wait: curl http://127.0.0.1:<port>/ready until {"status":"ready"}
# 4. probe, 5. docker stop voxstack-<family> before anything else GPU-related
```

Per-engine env vars, ports, and probe commands: `references/engines.md`.
VRAM budgets and swap procedures: `references/gpu.md`.

### D. Voice loop through the agent (needs the C1 stack + OpenAI key)

16 kHz mono PCM16 over `ws://127.0.0.1:8103/ws?session=<id>` (binary frames in,
binary PCM out; append ~1.5 s trailing silence so Silero VAD endpoints the turn).
Resample test wavs with `app.adapters.audio.wav_to_pcm16` + `resample_mono`.
Note: the agent always uses the gateway's *resident* STT/TTS — the WS loop only
covers non-resident engines indirectly (validated end to end on C1: 4.2 s spoken
reply to a real greeting clip). For custom engines, probe their
endpoints directly (sound in → text, text → sound) instead of forcing them
through the agent.

## 3. Debug playbook (symptom → cause → fix)

| Symptom | Likely cause | Fix |
|---|---|---|
| STT image exits immediately, `RuntimeError: Form requires python-multipart` | STT harness endpoint needs `Form`; image lacks the dep (repo venv masks it) | Add `python-multipart` to that engine's Dockerfile (all 4 STT images fixed; regression: `tests/test_engine_dockerfiles.py`) |
| vLLM container serves the wrong model id | Ran the upstream base image instead of the repo Dockerfile (ENTRYPOINT/ENV differ) | `docker build -f engines/<family>/Dockerfile`, verify `GET /v1/models` |
| `vllm serve: error: argument --compilation-config` showing CMD text as its value | Repo `CMD ["sh","-c","vllm serve …"]` appended to base `ENTRYPOINT ["vllm","serve"]` | CMD must be model + flags only (see `engines/cohere-transcribe/Dockerfile`) |
| Harness `/ready` stuck at `warm-failed: not a RIFF/WAVE file` | `warm()` posts raw bytes; server requires WAV | Silent-WAV warmup helper in `server.py` (granite/qwen3-asr/nemotron fixed) |
| `warm-failed: unknown language None …` | `warm()` omits a required field (libra requires `language`) | Pass a valid warmup value (`language="en"`) |
| `ModuleNotFoundError: torchaudio / accelerate / onnxruntime` at engine start | Transformers audio backends need them; not in slim image | granite: `torchaudio`; nemotron: `accelerate`; libra: `onnxruntime` (+`cmake build-essential` at build) |
| `HTTP 404 ... model 'cohere' does not exist` | Server serves the full HF id, adapter default short name | Pass full id (`CohereLabs/cohere-transcribe-2.0-vllm`) |
| `HTTP 400 Invalid or unsupported audio file` on cohere | Adapter posts raw PCM (`audio/x-pcm`); this server wants WAV | Probe with real WAV; adapter needs a WAV-framing option (open gap) |
| TTS `torch.OutOfMemoryError`, 35 MB free, proc holding ~6 GB | Over-subscribed split (STT ~15.6 GB resident) | Full `compose down` + fresh `up -d`; if still failing, TTS-alone to isolate; reduce STT budget or run sequentially (see `references/gpu.md`). The PyTorch hint `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the OOM text signals fragmentation, not a leak — still reboot the stack, not the host. |
| Defunct `VLLM::StageEngi` + pinned GBs after failed loads | Unclean kills leave core procs/zombies | `compose down` (removes containers); check `nvidia-smi` returns to ~1.7 GB baseline before retrying |
| Empty `/health` on cohere image, but `/v1/models` answers | That image build has no `/health` route | Use `/v1/models` for liveness there |

## 4. Rules for extending the framework

- New engine Dockerfile with an STT endpoint **must** include `python-multipart` (enforced by test).
- New `server.py warm()` **must** send valid inputs (WAV for STT, real text + required fields for TTS) — warmup gates `/ready`.
- New runtime Python deps must be imported at container start in the probe (don't trust the repo venv).
- Catalog `env_defaults` must use the engine's **real** env vars (`GRANITE_DEVICE`, `QWEN_ASR_DEVICE`, …), never a generic `DEVICE` no server reads.
- Canonical ports stay in `engines/ports.py`; host-side conflicts are resolved with `VOXSTACK_PORT_<FAMILY>`, and remapped engines need a matching gateway `ENGINE_BASE_URLS` entry.
- GPU-facing changes require a sequential live run (one engine at a time) + an entry in `E2E_SETUP_FINDINGS.md`.
