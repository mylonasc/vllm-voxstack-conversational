<h1 align="center">VoxStack</h1>

<p align="center">
  <strong>Local multi-model speech stack</strong> — Voxtral realtime transcription
  and Qwen3-TTS synthesis behind one gateway, with a Pipecat voice agent on top.
</p>

<p align="center">
  <a href="https://github.com/mylonasc/vllm-voxstack-conversational/actions/workflows/ci.yml"><img src="https://github.com/mylonasc/vllm-voxstack-conversational/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="docs/coverage.svg"><img src="docs/coverage.svg" alt="coverage: 87%"/></a>
  <a href="docs/typing.svg"><img src="docs/typing.svg" alt="typing: 95%"/></a>
</p>

<p align="center">
  📖 <strong><a href="https://mylonasc.github.io/vllm-voxstack-conversational/">Documentation &amp; benchmark site</a></strong>
  — guides, playable voice samples and filterable spike tables
  (tracks <code>main</code>; enable GitHub Pages on first deploy, see below)
</p>

A small FastAPI gateway for **speech models** served by
[vLLM](https://github.com/vllm-project/vllm): **Voxtral realtime
speech-to-text** and **Qwen3-TTS CustomVoice text-to-speech** (through
[vLLM-Omni](https://github.com/vllm-project/vllm-omni)).

The gateway keeps the GPU runtime in vLLM and adds the pieces a normal
application needs:

- a simple raw-PCM WebSocket protocol for browsers, mobile apps and devices;
- an OpenAI-Realtime passthrough for existing clients;
- a file-upload endpoint for batch and near-real-time transcription;
- health/readiness checks, optional API-key auth, CORS and session limits;
- an admin dashboard for engine metrics, logs and switching models;
- a Docker Compose stack that serves Voxtral or Qwen3-TTS with vLLM.

vLLM serves **exactly one model per process**, so the stack runs **two
engines**: `vllm` (Voxtral STT, port 8000) and `vllm-tts` (Qwen3-TTS,
port 8002). Each engine is chosen through container parameters (`MODEL` /
`MODEL_FAMILY`, `TTS_MODEL` / `TTS_MODEL_FAMILY`; `auto` infers the family
from the model id) and can be reloaded independently from the admin
dashboard without touching the other engine.

![VoxStack architecture](docs/architecture.svg)

Engine-by-engine map (models, canonical host ports, images, device policy):
[docs/architecture-engines.svg](docs/architecture-engines.svg).

## Supported engines

Every engine below is interchangeable behind one client interface
([contracts](docs/contracts/)): adding a model means adding an adapter, never
editing the gateway. Engine pages carry per-model details, serving images,
licenses and upstream links.

| Modality | Service / model | Adapter | Details |
|---|---|---|---|
| STT (streaming) | Voxtral realtime (`mistralai/Voxtral-Mini-4B-Realtime-2602`) | `voxtral-realtime` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/voxtral) |
| STT (batch) | Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0-vllm`) | `cohere-transcribe` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/cohere-transcribe) |
| STT (batch) | Granite TurboCTC (`ibm-granite/granite-speech-5.0-470m-turboctc`) | `granite-ctc` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/granite-turboctc) |
| STT (batch) | Qwen3-ASR (`Qwen/Qwen3-ASR-1.7B-hf`, `0.6B`) | `qwen3-asr` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/qwen3-asr) |
| STT (streaming) | Nemotron streaming (`nvidia/nemotron-speech-streaming-en-0.6b`) | `nemotron-streaming` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/nemotron-streaming) |
| STT (batch) | faster-whisper baseline (Systran, e.g. `tiny`) | `faster-whisper` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/faster-whisper) |
| TTS (streaming) | Qwen3-TTS CustomVoice (`Qwen/Qwen3-TTS-*-CustomVoice`) | `qwen3-tts` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/qwen3-tts) |
| TTS (chunked) | Libra-TTS (Ekam, 8 voices + 12 styles) | `libra-tts` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/libra-tts) |
| TTS (streaming) | Pocket TTS (Kyutai, cloning-capable) | `pocket-tts` | [notes](https://mylonasc.github.io/vllm-voxstack-conversational/docs/engines/pocket-tts) |

Any other OpenAI-compatible server also works through the generic
`openai-transcriptions` / `openai-speech` adapters. Per-engine serving
images, the `(repo, revision, quant, image)` compatibility matrix and the
P0 validation backlog live in [engines/](engines/README.md).

The gateway and the admin dashboard are separate containers. The admin
dashboard is a lightweight HTTP service with no GPU access and no Docker
socket; it controls vLLM through a small supervisor that runs **inside** the vLLM
container and owns the `vllm serve` process.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service name and links |
| `GET` | `/health` | Liveness, version, active sessions |
| `GET` | `/ready` | Readiness; checks the vLLM `/health` endpoint |
| `GET` | `/v1/models` | OpenAI-compatible model listing, with capability records |
| `GET` | `/engines` | Engine families and their base URLs |
| `ANY` | `/engines/{family}/{path}` | Single front door: proxied to the custom engine |
| `WS` | `/v1/realtime` | Transparent vLLM/OpenAI Realtime proxy |
| `WS` | `/v1/stream` | Simplified streaming protocol (raw PCM in, JSON events out) |
| `POST` | `/v1/audio/transcriptions` | Transcribe an uploaded audio/video file |
| `POST` | `/v1/audio/speech` | Synthesize speech (Qwen3-TTS engine) |

Interactive API docs are available at `http://localhost:8100/docs`.

The admin service has its own surface:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Dashboard (static HTML/JS, no CDN) |
| `GET` | `/health` | Admin liveness |
| `GET` | `/api/info` | Version and whether an admin key is required |
| `GET` | `/api/status` | Supervisor phase/model/GPU + vLLM models and metrics |
| `GET` | `/api/logs` | Tail of a `vllm serve` log (`?engine=tts` for TTS) |
| `GET` | `/api/catalog` | Curated multi-model catalog (Voxtral + Qwen3-TTS) |
| `POST` | `/api/models/plan` | Dry-run preview of a load payload via the factory bridge (validates + returns ordered actions, changes nothing) |
| `POST` | `/api/models/load` | Stop the current model and start another (`"engine":"tts"` targets TTS) |
| `POST` | `/api/models/unload` | Stop an engine and free the GPU (`{"engine":"tts"}` for TTS) |
| `POST` | `/api/models/restart` | Restart an engine (`{"engine":"tts"}` for TTS) |

## Quick start with Docker

### Requirements

- Linux host with an NVIDIA GPU and recent drivers;
- Docker with the NVIDIA Container Toolkit (`docker run --rm --gpus all ... nvidia-smi` should work);
- enough disk for the vLLM image and model weights;
- optional Hugging Face token for higher download limits.

If the NVIDIA runtime is not configured yet:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Start the stack

```bash
cp deploy/.env.example .env   # optional; edit SERVICE_API_KEY, HF token, etc.
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml logs -f vllm api admin
```

The first start downloads the model and can take several minutes. The vLLM
container starts the supervisor immediately, so the admin dashboard is available
while the model loads. Wait for the gateway to become healthy:

```bash
curl -s http://localhost:8100/health | python -m json.tool
curl -s http://localhost:8100/ready  | python -m json.tool
```

`/health` is a liveness check. `/ready` returns `503` until vLLM is reachable and
ready, so use it for load-balancer readiness probes.

Open the dashboard at <http://localhost:8101>. It is bound to `127.0.0.1` by
default; see [Admin dashboard and model switching](#admin-dashboard-and-model-switching).

### Transcribe a file

```bash
curl -s http://localhost:8100/v1/audio/transcriptions \
  -F "file=@recording.wav" \
  -F "model=mistralai/Voxtral-Mini-4B-Realtime-2602" \
  -F "response_format=verbose_json"
```

If `SERVICE_API_KEY` is set:

```bash
curl -s http://localhost:8100/v1/audio/transcriptions \
  -H "Authorization: Bearer $SERVICE_API_KEY" \
  -F "file=@recording.wav"
```

### Open the browser demo

```bash
./scripts/serve-demos.sh
```

Open <http://localhost:5173>, leave the gateway URL at
`http://localhost:8100`, press **Start**, and speak.

Microphone capture requires a secure context: `localhost` works, but a remote
HTTP origin does not. Use HTTPS (or an SSH tunnel to `localhost`) for remote
deployments.

## Admin dashboard and model switching

vLLM serves exactly one model per process, so the vLLM image runs a
stdlib-only supervisor (`apps/supervisor/vllm_supervisor.py`) as its entrypoint: it
owns `vllm serve` and exposes a control API on internal port `8001`. The
`admin` container (`:8101`) drives load/unload/restart through it, per
engine, without recreating containers. A switch is disruptive (cold start,
minutes); either engine reloads independently of the other.

Open <http://localhost:8101>, or use HTTP directly:

```bash
curl -s http://localhost:8101/api/status | python -m json.tool
curl -s http://localhost:8101/api/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "engine": "tts"}'
```

Setup, security (`ADMIN_API_KEY`, `SUPERVISOR_API_KEY`, allow-lists) and the
dashboard tour: [Setup](https://mylonasc.github.io/vllm-voxstack-conversational/docs/setup).
Full endpoint table: [HTTP API](https://mylonasc.github.io/vllm-voxstack-conversational/docs/http-api).

## Local development

`docker compose -f deploy/compose.yaml up -d --build` is the recommended
path (correct vLLM/VLLM-Omni images, audio extras, supervisor wiring). To
run pieces on the host instead — vLLM yourself, then the gateway with
Python 3.10+ and `ffmpeg` on `PATH` for non-PCM uploads:

```bash
vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 --tokenizer-mode mistral
uv venv .venv
uv pip install --python .venv/bin/python -r deploy/requirements.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8100
```

Voxtral needs `mistral-common[audio]`, `librosa`, `soxr` (baked into
`deploy/Dockerfile.vllm`); Qwen3-TTS needs `--omni --trust-remote-code`
(the supervisor picks flags from `MODEL_FAMILY`).

## Configuration

Everything is environment variables (the gateway reads `.env`; Compose
interpolates it too). The full list with defaults lives in
[`deploy/.env.example`](deploy/.env.example):

- engines: `MODEL`/`MODEL_FAMILY`, `TTS_*`, `VLLM_*` sizing knobs;
- gateway: `SERVICE_API_KEY`, `MAX_SESSIONS`, `MAX_AUDIO_SECONDS`, …;
- factory: `VOXSTACK_PORT_<FAMILY>`, `VOXSTACK_HF_CACHE`, `ENGINE_BASE_URLS` ([factory docs](https://mylonasc.github.io/vllm-voxstack-conversational/docs/factory));
- admin/supervisor: `ADMIN_*`, `SUPERVISOR_*`, timeouts, allow-lists.

Key tables are repeated on the [Setup](https://mylonasc.github.io/vllm-voxstack-conversational/docs/setup) page; GPU sizing on
[Operations](https://mylonasc.github.io/vllm-voxstack-conversational/docs/operations).

## Authentication

Set `SERVICE_API_KEY` to require a key (unset = open). HTTP:
`Authorization: Bearer` or `X-API-Key`. WebSockets: `?api_key=` or the
`openai-insecure-api-key.<key>` subprotocol (browsers cannot set WS
headers). `VLLM_API_KEY` authenticates upstream separately.

```bash
curl -H "Authorization: Bearer $SERVICE_API_KEY" ...
```

Details: [HTTP API](https://mylonasc.github.io/vllm-voxstack-conversational/docs/http-api).

## Protocols

Wire details live in code (`app/realtime.py`, `app/main.py`); the endpoint
reference is on the [HTTP API](https://mylonasc.github.io/vllm-voxstack-conversational/docs/http-api) page. In short:
`WS /v1/realtime` is a transparent vLLM/OpenAI proxy; `WS /v1/stream`
takes raw PCM16 with JSON events; `POST /v1/audio/transcriptions` takes
file uploads (ffmpeg-converted); `POST /v1/audio/speech` synthesizes
(Qwen3-TTS; `stream:true` relays SSE as base64 PCM).

## Examples

Browser demos (serve first: `./scripts/serve-demos.sh`, open
<http://localhost:5173>): mic STT (`index.html`), TTS (`tts.html`), and the
[voice agent](https://mylonasc.github.io/vllm-voxstack-conversational/docs/agent) (`agent.html`, needs `OPENAI_API_KEY` plus both
engines). Python clients live in `examples/python/`:

```bash
pip install sounddevice websockets
python examples/python/mic_stream.py --url ws://localhost:8100 --api-key "$SERVICE_API_KEY"
```

See the [voice agent](https://mylonasc.github.io/vllm-voxstack-conversational/docs/agent) page for the pipeline, voices and
cloning.

## Selecting models and running custom engines (factory)

The base Compose stack serves one fixed pair. The `factory/` module selects
any STT/TTS/LLM combination, validates it, and emits the setup to run it —
including the 7 custom harness engines (one container each, reachable through
the gateway `/engines/*` proxy). Full reference:
[factory docs](https://mylonasc.github.io/vllm-voxstack-conversational/docs/factory).

```bash
PYTHONPATH=. python -m factory list --role stt   # inspect the 17-model catalog
PYTHONPATH=. python -m factory plan --stt <id> --tts <id>   # validate (dry-run)
PYTHONPATH=. python -m factory up --stt <id> --tts <id> --out compose.factory.yaml
docker compose -f deploy/compose.yaml -f compose.factory.yaml up -d <service>
PYTHONPATH=. python -m factory tui   # deploy, monitor, and control; press ? for setup help
```

Run custom engines **strictly sequentially** on a single GPU (the vLLM
residents hold ~60% + ~18% of VRAM; on-demand GPU engines need them stopped
first — CPU-first engines coexist). Port conflicts are remapped with
`VOXSTACK_PORT_<FAMILY>` and weights are shared via `VOXSTACK_HF_CACHE`
(see `deploy/.env.example`).

## Testing and linting

The test suite runs against a fake vLLM WebSocket server; no GPU or model is
needed.

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/ruff check app apps factory tests examples/python scripts
.venv/bin/python -m compileall -q app apps factory tests examples/python scripts
```

The lightweight coverage badge measures `app`, `apps.admin`, `apps.supervisor`,
and `factory`. To reproduce that measurement:

```bash
.venv/bin/python -m pytest --cov=app --cov=apps.admin --cov=apps.supervisor --cov=factory --cov-report=term -q
```

Typing (`docs/typing.svg`) is the share of annotated parameters and return
annotations across `app`, `apps`, and `factory`, counted with stdlib `ast` (no type
checker required). Both badges refresh together via
`scripts/update_badges.sh` — run it before pushing a PR that changes tests
or annotations.

CI also installs `deploy/requirements-agent.txt` to run the CPU-only Pipecat
tests. Its coverage check includes the agent and requires 85% across `app`,
`apps`, and `factory`. The 85% bar is enforced by `--cov-fail-under=85` in
the test job. See the [CI test
setup](https://mylonasc.github.io/vllm-voxstack-conversational/operations#cpu-only-ci-tests)
to reproduce it locally.

The WAV conversion test is skipped automatically when `ffmpeg` is unavailable.
The admin and supervisor tests use a fake supervisor/vLLM and need no GPU. The
tests cover:

- health, readiness, model listing and API-key enforcement;
- binary and base64 streaming, final commits, malformed controls and limits;
- the OpenAI Realtime passthrough;
- raw PCM and ffmpeg-converted batch uploads, response formats and size limits;
- authentication over WebSocket subprotocols/query parameters;
- the upstream-unavailable error path;
- admin status aggregation, metrics parsing, catalog compatibility and
  control forwarding;
- supervisor command construction (both families), model validation and
  load-option bounds;
- TTS proxying, including the default-model injection and auth.

## Operational notes and limits

Single-GPU discipline (sequential engines, allocator-luck co-runs, 24 GB
budgets), the recovery ladder, the swap procedure and the vLLM recipe/flag
defaults: [Operations & GPU discipline](https://mylonasc.github.io/vllm-voxstack-conversational/docs/operations). Rule of thumb:
`--max-model-len 4096` fits about 5 minutes of audio — raise it (and the
KV-cache budget) together with `MAX_AUDIO_SECONDS`.

## Troubleshooting

Full guide, organized by symptom, on the docs site:
[Troubleshooting](https://mylonasc.github.io/vllm-voxstack-conversational/docs/troubleshooting).

| Symptom | Fix pointer |
| --- | --- |
| TTS `OutOfMemoryError` / supervisor phase `error` | [Recovery ladder](https://mylonasc.github.io/vllm-voxstack-conversational/docs/operations#oom-diagnosis--recovery-ladder): `compose down`, baseline check, fresh `up -d` |
| Dashboard load fails or times out | Cold start takes minutes; check vLLM logs, `HF_TOKEN`, `ADMIN_ALLOWED_MODELS` |
| `/ready` 503 / "Could not connect to vLLM" | Check container logs, `VLLM_BASE_URL`, `:8000/health`, `VLLM_API_KEY` |
| `401 Invalid or missing API key` | `Authorization: Bearer` / `X-API-Key`; WS uses `?api_key=` |
| `ffmpeg could not decode` | Verify audio track; upload raw PCM; install ffmpeg outside Docker |
| Browser mic dead | Needs `https`/`localhost`, granted permission, HTTP (never `file://`) |

## Repository layout

```text
app/         FastAPI gateway (STT/TTS/realtime/batch, OpenAI-compatible)
apps/admin/  dashboard service (status, catalog, load/unload/restart)
apps/agent/  Pipecat voice-agent service (port 8103)
factory/     model selection + service orchestration (stdlib-only)
apps/supervisor/  stdlib-only vLLM process supervisor (in-container entrypoint)
engines/     custom engine images + shared harness (ports in engines/ports.py)
tests/       fake-vLLM / fake-supervisor integration tests
examples/    browser demos + python clients
scripts/     serve-demos.sh, factory_e2e_matrix.py, update_badges.sh
deploy/      compose stack, Dockerfiles, requirements, .env.example
spikes/      time-boxed experiments (never imported by serving code)
docs/        architecture SVGs (single-sourced to the docs site), contracts
```
