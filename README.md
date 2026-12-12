<h1 align="center">VoxStack</h1>

<p align="center">
  <strong>Local multi-model speech stack</strong> — Voxtral realtime transcription
  and Qwen3-TTS synthesis behind one gateway, with a Pipecat voice agent on top.
</p>

<p align="center">
  <a href="https://github.com/mylonasc/vllm-voxstack-conversational/actions/workflows/ci.yml"><img src="https://github.com/mylonasc/vllm-voxstack-conversational/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="docs/coverage.svg"><img src="docs/coverage.svg" alt="coverage: 68%"/></a>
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
| STT (streaming) | Voxtral realtime (`mistralai/Voxtral-Mini-4B-Realtime-2602`) | `voxtral-realtime` | [notes](docs/engines/voxtral.md) |
| STT (batch) | Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0-vllm`) | `cohere-transcribe` | [notes](docs/engines/cohere-transcribe.md) |
| STT (batch) | Granite TurboCTC (`ibm-granite/granite-speech-5.0-470m-turboctc`) | `granite-ctc` | [notes](docs/engines/granite-turboctc.md) |
| STT (batch) | Qwen3-ASR (`Qwen/Qwen3-ASR-1.7B-hf`, `0.6B`) | `qwen3-asr` | [notes](docs/engines/qwen3-asr.md) |
| STT (streaming) | Nemotron streaming (`nvidia/nemotron-speech-streaming-en-0.6b`) | `nemotron-streaming` | [notes](docs/engines/nemotron-streaming.md) |
| STT (batch) | faster-whisper baseline (Systran, e.g. `tiny`) | `faster-whisper` | [notes](docs/engines/faster-whisper.md) |
| TTS (streaming) | Qwen3-TTS CustomVoice (`Qwen/Qwen3-TTS-*-CustomVoice`) | `qwen3-tts` | [notes](docs/engines/qwen3-tts.md) |
| TTS (chunked) | Libra-TTS (Ekam, 8 voices + 12 styles) | `libra-tts` | [notes](docs/engines/libra-tts.md) |
| TTS (streaming) | Pocket TTS (Kyutai, cloning-capable) | `pocket-tts` | [notes](docs/engines/pocket-tts.md) |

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

vLLM serves **exactly one model per process** and has no runtime
load/unload API (`/load` only toggles load reporting, and `/sleep`/`/wake_up` do
not exist). To let an operator switch models without recreating containers, the
vLLM image runs a small supervisor as its entrypoint:

- `supervisor/supervisor.py` is **standard-library only**, starts `vllm serve` as
  a child process, and exposes a control API on the **internal** port `8001`;
- the `admin` container is a separate `python:3.12-slim` service on port `8101`
  that calls the supervisor over the Compose network;
- neither the admin container nor the supervisor needs Docker, a GPU, or extra
  Python packages beyond what they already use.

Loading a model stops the current `vllm serve` process (freeing GPU memory),
then starts a new one. A model switch is therefore disruptive and takes as long
as a cold start, commonly several minutes; the dashboard shows the `starting`
phase and streams the log meanwhile. Unload stops vLLM without starting another
model. Restart reuses the current arguments.

### Using the dashboard

Open <http://localhost:8101> after `docker compose -f deploy/compose.yaml up`. The dashboard shows:

- the active model, supervisor phase, PID and uptime;
- vLLM engine statistics parsed from its Prometheus `/metrics` endpoint
  (requests running/waiting, time-to-first-token, end-to-end latency, token
  counters, KV-cache utilisation, WebSocket connections);
- GPU memory, utilisation and temperature from `nvidia-smi`, plus the processes
  using the card;
- a curated catalog of Voxtral and Qwen3-TTS models, with a note when a
  model is not compatible with this gateway's realtime or TTS paths;
- a custom-model load form (max model length, KV-cache bytes, GPU memory
  utilisation, extra `vllm serve` flags) and the live vLLM log.
- a **Demos & pipeline** card linking the full interactive loop and its
  stages: the voice agent pipeline (microphone → gateway STT → LLM →
  gateway TTS → speaker), the standalone STT/TTS browser demos, and the
  gateway API docs. Serve the demos with `./scripts/serve-demos.sh`, then
  open them from the dashboard (the card warns when the demo server is
  down and tells you the script to run). The linked URLs come from `GATEWAY_PUBLIC_URL`,
  `AGENT_PUBLIC_URL` and `DEMOS_PUBLIC_URL` (unset `DEMOS_PUBLIC_URL` to
  hide the demo links).
- a family selector on the load form (auto/voxtral/qwen3-tts); the
  supervisor picks the standard or vLLM-Omni runtime flags accordingly;
- an engine selector on the load form (STT vs TTS) plus a TTS engine
  status row; one-click catalog loads route TTS models to the TTS engine;

The STT engine must run a **streaming** Voxtral variant for `/v1/stream`,
`/v1/realtime` and batch transcription; the TTS engine must run a
**Qwen3-TTS CustomVoice** model for `POST /v1/audio/speech`. Each engine is
reloaded independently, so switching one never disturbs the other. Offline
models such as `Voxtral-Mini-3B-2507` can be served by vLLM, but neither
gateway path works with them; the catalog marks these as `offline`.

The same actions are available over HTTP:

```bash
# Show supervisor state + vLLM metrics
curl -s http://localhost:8101/api/status | python -m json.tool

# Load a model on the STT engine (partial payloads inherit defaults)
curl -s http://localhost:8101/api/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model": "mistralai/Voxtral-Mini-4B-Realtime-Arabic"}'

# Load a TTS model on the TTS engine
curl -s http://localhost:8101/api/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "engine": "tts"}'

# Stop the TTS engine and free its GPU share
curl -s -X POST http://localhost:8101/api/models/unload \
  -H 'Content-Type: application/json' \
  -d '{"engine": "tts"}'

# Restart the STT engine with its current model and arguments
curl -s -X POST http://localhost:8101/api/models/restart

# Tail the TTS engine log
curl -s 'http://localhost:8101/api/logs?engine=tts&lines=50'
```

Each supervisor records its last successfully loaded model in the shared
`vllm-admin` volume (`state.json` for STT, `state-tts.json` for TTS). When
`ADMIN_RESTORE_LAST_MODEL=true` (the default), a container restart brings
back that model instead of the configured default. The gateway mounts the
same volume read-only and reads `ADMIN_STATE_FILE` / `ADMIN_STATE_FILE_TTS`
on each request, so `/v1/models`, `/v1/stream`, batch uploads and TTS follow
an admin model switch without a restart.

### Security

- The dashboard binds to `127.0.0.1` by default (`ADMIN_BIND`). Set
  `ADMIN_BIND=0.0.0.0` only behind a trusted proxy/VPN, and set `ADMIN_API_KEY`
  whenever the dashboard is reachable from another machine.
- `ADMIN_API_KEY` protects every `/api/*` route (`X-Admin-Key: <key>` or
  `Authorization: Bearer <key>`). The static dashboard is always served so the
  browser can prompt for the key; the key is kept in `sessionStorage`.
- `SUPERVISOR_API_KEY` is an optional shared secret between the admin container
  and the supervisor. The supervisor port `8001` is **never published**; it is
  reachable only on the Compose network.
- `ADMIN_ALLOWED_MODELS` is a comma-separated allow-list of model ids. Leave it
  empty to allow any valid Hugging Face id, or set it to constrain what operators
  can load.

The supervisor accepts `POST /load`, `/unload` and `/restart`, and serves
`GET /health`, `/ready`, `/status`, `/logs` and `/defaults`. Compose points the
vLLM healthcheck at the supervisor's `/ready`, which proxies vLLM readiness, so
the container stays `unhealthy` while a model is loading and reports healthy only
when vLLM can serve requests.

## Local development

Run vLLM yourself, then start the gateway with Python 3.10+:

```bash
# Terminal 1a: vLLM with Voxtral (example; adjust GPU/memory settings)
vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --tokenizer-mode mistral \
  --max-model-len 8192 \
  --kv-cache-memory-bytes 10737418240 \
  --compilation_config '{"cudagraph_mode":"PIECEWISE"}'

# Terminal 2: the gateway
uv venv .venv
uv pip install --python .venv/bin/python -r deploy/requirements.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8100
```

Voxtral needs the audio extras that are baked into `deploy/Dockerfile.vllm`
(`mistral-common[audio]`, `librosa`, `soxr`, recent `transformers`). If you use
a plain vLLM image, install those packages into the vLLM environment.

# Terminal 1b: vLLM-Omni with Qwen3-TTS (serves `/v1/audio/speech`)
```bash
vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --omni --trust-remote-code --port 8000
```

The Compose image is based on `vllm/vllm-omni`, which serves both families:
Voxtral uses the standard flags, Qwen3-TTS adds `--omni
--trust-remote-code`. The supervisor picks the flags from `MODEL_FAMILY`.

The gateway also needs `ffmpeg` on `PATH` for non-PCM uploads. Without it, raw
PCM (`audio/pcm` or a `.pcm`/`.raw`/`.s16le` extension) still works.

`docker compose -f deploy/compose.yaml up -d --build` is the recommended path because it builds both
correct environments for you.

## Configuration

All gateway settings are environment variables, and the gateway reads `.env` when
present. Docker Compose also reads `.env` for interpolation; the variables below
are passed into the `api` container explicitly.

### Service

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `voxstack-api` | Service name in logs and health output |
| `HOST` | `0.0.0.0` | Bind address used by your launcher |
| `PORT` | `8100` | Documented service port (set the port in your launch command) |
| `LOG_LEVEL` | `INFO` | Python log level |
| `CORS_ORIGINS` | `*` | Comma-separated origins, or `*` |
| `SERVICE_API_KEY` | unset | Enables API-key auth when set |

### vLLM upstream

| Variable | Default | Description |
| --- | --- | --- |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000` | vLLM OpenAI server base URL |
| `VLLM_REALTIME_PATH` | `/v1/realtime` | Realtime WebSocket path |
| `VLLM_API_KEY` | unset | Sent to vLLM as a bearer token when set |
| `MODEL` | `mistralai/Voxtral-Mini-4B-Realtime-2602` | Model id sent to vLLM (`VOXTRAL_MODEL` still works as an alias) |
| `MODEL_FAMILY` | `auto` | Serving family: `auto`, `voxtral` or `qwen3-tts` |
| `VLLM_TTS_PATH` | `/v1/audio/speech` | TTS HTTP path on the vLLM server |
| `VLLM_TTS_BASE_URL` | unset (falls back to `VLLM_BASE_URL`) | Engine serving TTS (compose: `http://vllm-tts:8000`) |
| `ADMIN_STATE_FILE_TTS` | unset | TTS engine state file (compose: `/cache/vllm-admin/state-tts.json`) |
| `UPSTREAM_CONNECT_TIMEOUT` | `30` | WebSocket connect timeout (seconds) |
| `UPSTREAM_PING_INTERVAL` | `20` | Upstream WebSocket ping interval (`0` disables) |
| `UPSTREAM_PING_TIMEOUT` | `20` | Upstream ping timeout (`0` disables) |
| `UPSTREAM_MAX_MESSAGE_BYTES` | `16777216` | Maximum upstream message size |

### Sessions and audio

| Variable | Default | Description |
| --- | --- | --- |
| `MAX_SESSIONS` | `4` | Concurrent realtime + batch sessions |
| `SESSION_ACQUIRE_TIMEOUT` | `0.25` | Seconds a new session waits for a slot |
| `SESSION_IDLE_TIMEOUT` | `0` | Close idle `/v1/stream` sessions after N seconds (`0` disables) |
| `MAX_AUDIO_SECONDS` | `600` | Per-session/upload audio limit (`0` disables) |
| `AUDIO_CHUNK_BYTES` | `4096` | PCM chunk size forwarded to vLLM |
| `SAMPLE_RATE` | `16000` | Realtime input sample rate; do not change |

### Batch uploads

| Variable | Default | Description |
| --- | --- | --- |
| `MAX_UPLOAD_BYTES` | `536870912` | Maximum upload size (512 MiB) |
| `BATCH_TIMEOUT` | `600` | Maximum time waiting for a batch result |
| `TTS_TIMEOUT` | `300` | Maximum time waiting for TTS synthesis |
| `FFMPEG_BIN` | `ffmpeg` | ffmpeg executable |

### Compose / vLLM overrides

These are read by `deploy/compose.yaml`; they are not gateway settings.

| Variable | Default | Description |
| --- | --- | --- |
| `VLLM_BASE_IMAGE` | `vllm/vllm-omni:v0.34.0` | Unified base image for `deploy/Dockerfile.vllm` (Voxtral + Qwen3-TTS) |
| `VLLM_MAX_MODEL_LEN` | `8192` | vLLM context length (audio + output tokens) |
| `VLLM_KV_CACHE_MEMORY_BYTES` | `5368709120` | STT KV-cache size in bytes (5 GiB) |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.60` | Fraction of GPU memory the STT engine may reserve |
| `TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | Model served by the TTS engine |
| `TTS_MODEL_FAMILY` | `qwen3-tts` | Serving family of the TTS engine |
| `TTS_MAX_MODEL_LEN` | `4096` | TTS engine context length |
| `TTS_KV_CACHE_MEMORY_BYTES` | `1073741824` | TTS talker KV-cache size (1 GiB; decoder stage auto-profiles) |
| `TTS_GPU_MEMORY_UTILIZATION` | `0.18` | GPU fraction reserved by the fused single-stage TTS engine |
| `TTS_EXTRA_ARGS` | unset | Extra `vllm serve` flags for the TTS engine only |
| `TTS_ADMIN_ALLOWED_MODELS` | unset | Allow-list applied to the TTS engine only |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | unset | Hugging Face token for model downloads |

Inside Compose, `VLLM_BASE_URL` is fixed to `http://vllm:8000` so the gateway
reaches the vLLM service. Set it to `http://127.0.0.1:8000` only when running the
gateway directly on the host.

### Factory (model selection + custom engines)

| Variable | Default | Description |
| --- | --- | --- |
| `VOXSTACK_PORT_<FAMILY>` | unset (canonical `engines/ports.py`) | Remap one engine's host port, e.g. `VOXSTACK_PORT_GRANITE_TURBOCTC=8022`. Container ports never change. Families: `faster-whisper`, `pocket-tts`, `granite-turboctc`, `qwen3-asr`, `nemotron-streaming`, `libra-tts`, `cohere-transcribe`, `voxtral`, `qwen3-tts` |
| `VOXSTACK_HF_CACHE` | `voxstack-hf-cache` | Shared Hugging Face weight cache for custom engines: a docker volume name or a host bind path |
| `ENGINE_BASE_URLS` | unset (canonical localhost ports) | Gateway per-family override, e.g. `'{"granite-turboctc": "http://127.0.0.1:8022"}'` — required when an engine's host port is remapped |

### Admin service

These configure the `admin` container.

| Variable | Default | Description |
| --- | --- | --- |
| `ADMIN_BIND` | `127.0.0.1` | Host interface for the dashboard (`0.0.0.0` to expose it) |
| `ADMIN_API_KEY` | unset | Requires a key on every `/api/*` request |
| `SUPERVISOR_URL` | `http://127.0.0.1:8001` | STT supervisor URL (Compose sets `http://vllm:8001`) |
| `SUPERVISOR_TTS_URL` | unset | TTS supervisor URL (Compose sets `http://vllm-tts:8001`) |
| `SUPERVISOR_API_KEY` | unset | Shared secret sent to the supervisor |
| `VLLM_URL` | `http://127.0.0.1:8000` | STT vLLM URL for `/v1/models` and `/metrics` |
| `VLLM_TTS_URL` | unset | TTS vLLM URL for `/v1/models` and `/metrics` |
| `ADMIN_REQUEST_TIMEOUT` | `10` | Timeout for status/log reads (seconds) |
| `ADMIN_CONTROL_TIMEOUT` | `90` | Timeout for load/unload/restart calls (seconds) |
| `ADMIN_LOGS_DEFAULT_LINES` | `200` | Default log tail length |
| `GATEWAY_PUBLIC_URL` | `http://127.0.0.1:8100` | Browser-reachable gateway URL for dashboard links |
| `AGENT_PUBLIC_URL` | `http://127.0.0.1:8103` | Browser-reachable voice-agent URL for dashboard links |
| `DEMOS_PUBLIC_URL` | `http://127.0.0.1:5173` | Standalone demo server URL; unset hides demo links |

### vLLM supervisor

These configure `supervisor/supervisor.py` inside the vLLM container. Compose
passes them from `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL` | `mistralai/Voxtral-Mini-4B-Realtime-2602` | Initial model (`VOXTRAL_MODEL` still works as an alias) |
| `MODEL_FAMILY` | `auto` | Initial serving family: `auto`, `voxtral` or `qwen3-tts` |
| `VLLM_MAX_MODEL_LEN` | `8192` | Default context length |
| `VLLM_KV_CACHE_MEMORY_BYTES` | `5368709120` | Default KV-cache size (STT, 5 GiB) |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.60` | Default GPU memory fraction (STT) |
| `VLLM_COMPILATION_CONFIG` | unset (Voxtral defaults to `{"cudagraph_mode":"PIECEWISE"}`, Qwen3-TTS to none) | Compilation config; `null` disables it |
| `VLLM_EXTRA_ARGS` | unset | Extra `vllm serve` flags (shell-quoted) |
| `VLLM_START_TIMEOUT` | `1800` | Seconds to wait for a new engine to become ready |
| `VLLM_STOP_TIMEOUT` | `30` | Seconds to wait for the old process to exit before `SIGKILL` |
| `ADMIN_RESTORE_LAST_MODEL` | `true` | Restore the last loaded model on container restart |
| `ADMIN_STATE_FILE` | `/cache/vllm-admin/state.json` | Where the last model is persisted |
| `ADMIN_ALLOWED_MODELS` | unset | Comma-separated allow-list of loadable model ids |
| `SUPERVISOR_API_KEY` | unset | Optional control-API secret |
| `SUPERVISOR_LOG_LINES` | `800` | Size of the in-memory log ring buffer |

`ADMIN_STATE_FILE` / `ADMIN_STATE_FILE_TTS` are also read by the gateway (inside Compose) so it follows the
supervisor's current model. It is unset when running the gateway on the host.

## Authentication

Set `SERVICE_API_KEY` to require a key. When it is unset, authentication is
disabled.

HTTP clients can use either header:

```bash
curl -H "Authorization: Bearer $SERVICE_API_KEY" ...
curl -H "X-API-Key: $SERVICE_API_KEY" ...
```

WebSocket clients can use any of:

- `Authorization: Bearer <key>` (non-browser clients);
- `?api_key=<key>` in the URL;
- the OpenAI browser convention: the subprotocol
  `openai-insecure-api-key.<key>`.

Browsers cannot set arbitrary WebSocket headers, so the subprotocol or query
parameter is required there. The browser subprotocol is never forwarded to vLLM
when it carries the service key. Upstream authentication is handled separately
by `VLLM_API_KEY`.

If `VLLM_API_KEY` is unset, a non-browser client that has no service key configured
can pass a vLLM key through `openai-insecure-api-key.<vllm-key>` and the gateway
forwards it upstream. For any public deployment, prefer setting `SERVICE_API_KEY`
and keeping the vLLM key private.

## Protocols

The audio format for both WebSocket endpoints is:

- signed 16-bit little-endian PCM (`pcm_s16le`);
- mono;
- 16,000 samples per second;
- no container/header (raw samples).

The model itself derives partial text as audio arrives. Voxtral's default
transcription delay is 480 ms, so expect partials to trail the speaker slightly.

### `POST /v1/audio/speech` — text-to-speech

Available when the engine runs a Qwen3-TTS CustomVoice model. The gateway
forwards the JSON body to vLLM, defaults `model` to the currently served model
and returns the upstream audio content type:

```bash
curl -s http://localhost:8100/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from VoxStack.", "voice": "ryan"}' \
  --output speech.wav
```

Add `"stream": true` to pass vLLM-Omni's SSE stream through as it is written
instead of buffering the whole utterance. Audio then starts as soon as the
first chunk is ready (~15 ms instead of ~0.7 s on the reference host):

```bash
curl -N http://localhost:8100/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from VoxStack.", "voice": "ryan", "stream": true}'
```

Streaming responses are `text/event-stream`; each `speech.audio.delta` event
carries base64 PCM in `audio` plus `sample_rate` and `channels`. The gateway
also adds `Cache-Control: no-cache` and `X-Accel-Buffering: no` so proxies do
not re-buffer the stream. Without `stream`, the response is buffered and the
content type follows the requested `response_format` (WAV by default).

The request needs `input` (the text); `voice` selects a predefined CustomVoice
speaker and `model` overrides the served model. When a Voxtral model is loaded
instead, this endpoint returns the upstream error (usually `404` or `400`).

The 0.6B CustomVoice checkpoint ships these speakers (the engine also lists them
at `GET /v1/audio/voices`). Use each speaker's native language in `language`
(`Auto` is the default) for the best results:

| Voice | Description | Native language |
| --- | --- | --- |
| `vivian` | Bright young female voice | Chinese |
| `serena` | Warm, gentle young female voice | Chinese |
| `uncle_fu` | Seasoned male voice, mellow timbre | Chinese |
| `dylan` | Youthful Beijing male voice | Chinese (Beijing) |
| `eric` | Lively Chengdu male voice | Chinese (Sichuan) |
| `ryan` | Dynamic male voice with rhythm | English |
| `aiden` | Sunny American male voice | English |
| `ono_anna` | Playful Japanese female voice | Japanese |
| `sohee` | Warm Korean female voice | Korean |
| `default` | Model default voice | — |

The model also supports German, French, Russian, Portuguese, Spanish and
Italian via `language`.

### `WS /v1/stream` — simple protocol

Query parameters:

| Parameter | Required | Description |
| --- | --- | --- |
| `model` | no | Model id; defaults to `MODEL` |
| `language` | no | Optional ISO-639-1 hint, forwarded when supported |
| `prompt` | no | Optional vocabulary/context hint, forwarded when supported |
| `api_key` | no | Service key when `SERVICE_API_KEY` is set |

Connection sequence:

1. The server accepts the socket and sends `session.created`.
2. The client sends audio as **binary WebSocket frames** containing raw PCM.
3. The server forwards audio to vLLM and relays partial events.
4. The client finishes by sending a final commit:
   `{"type":"input_audio_buffer.commit","final":true}`.
5. The server sends the remaining partials, then `transcription.done`, and closes.

`session.created` looks like:

```json
{
  "type": "session.created",
  "id": "sess-...",
  "model": "mistralai/Voxtral-Mini-4B-Realtime-2602",
  "language": null,
  "encoding": "pcm_s16le",
  "sample_rate": 16000,
  "channels": 1,
  "max_audio_seconds": 240.0
}
```

Transcript events mirror vLLM's realtime events:

```json
{"type": "transcription.delta", "delta": "Hello"}
```

```json
{
  "type": "transcription.done",
  "text": "Hello world.",
  "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
}
```

Control messages (sent as JSON text frames):

| Message | Meaning |
| --- | --- |
| `{"type":"input_audio_buffer.append","audio":"<base64 PCM>"}` | Send audio as base64 instead of a binary frame |
| `{"type":"input_audio_buffer.commit","final":false}` | Forward a non-final commit |
| `{"type":"input_audio_buffer.commit","final":true}` | End input and request the final transcript |
| `{"type":"ping"}` | Server replies `{"type":"pong"}` |
| `{"type":"close"}` | End input, wait for `transcription.done`, then close |

Errors are reported as `{"type":"error","error":"..."}`. Common cases are
malformed JSON, invalid base64, an unsupported event, the audio limit being
reached, or vLLM being unavailable.

To get a final transcript, send the final commit (or `close`). Simply dropping
the TCP connection cancels the session and may not produce `transcription.done`.
Binary and base64 audio can be mixed in one session.

### `WS /v1/realtime` — OpenAI Realtime passthrough

This endpoint proxies frames in both directions to vLLM. The client must speak
vLLM's realtime protocol itself. The handshake is:

1. Receive `session.created` from the server.
2. Send `session.update` with `model` (and optionally `language`/`prompt` if your
   vLLM build supports them).
3. Send a non-final `input_audio_buffer.commit`.
4. Append base64 PCM with `input_audio_buffer.append`.
5. Send `{"type":"input_audio_buffer.commit","final":true}` and read
   `transcription.done`.

Use this endpoint when you already have an OpenAI-Realtime-compatible client and
want to keep it. Use `/v1/stream` if you want a simpler wire format.

### `POST /v1/audio/transcriptions`

Multipart form fields:

| Field | Required | Description |
| --- | --- | --- |
| `file` | yes | Audio/video file, or headerless PCM16 |
| `model` | no | Model id; defaults to `MODEL` |
| `language` | no | Optional language hint |
| `prompt` | no | Optional vocabulary/context hint |
| `response_format` | no | `json` (default), `text`, or `verbose_json` |

Non-PCM uploads are decoded with ffmpeg to 16 kHz mono PCM before being streamed
through the same realtime upstream. Raw PCM is sent directly and must have an
even number of bytes. A `.pcm`, `.raw`, `.s16le` or `.pcm16` extension, or a
`audio/pcm` content type, marks a raw upload. An `application/octet-stream`
upload is treated as raw only when its filename has a raw-PCM suffix.

Response formats:

```json
{"text": "Hello world."}
```

`text` returns the transcript as plain text. `verbose_json` returns:

```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 12.5,
  "text": "Hello world.",
  "model": "mistralai/Voxtral-Mini-4B-Realtime-2602",
  "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
}
```

Convert to raw PCM manually if you want to control the pipeline:

```bash
ffmpeg -i recording.mp3 -vn -ac 1 -ar 16000 -f s16le -acodec pcm_s16le recording.pcm
curl -s http://localhost:8100/v1/audio/transcriptions \
  -F "file=@recording.pcm;type=audio/pcm"
```

## Examples

### Browser microphone

`examples/browser/index.html` is a standalone demo. It captures the microphone,
downsamples to 16 kHz with an `AudioContext`, converts to PCM16 and streams over
`/v1/stream` (serve it first: `./scripts/serve-demos.sh`):

```bash
./scripts/serve-demos.sh
```

### Browser text-to-speech

`examples/browser/tts.html` (same server, `/tts.html`) posts the text to
`/v1/audio/speech` and plays the returned audio with a download link. It needs
a Qwen3-TTS model loaded; the page defaults to the 0.6B CustomVoice model.

### Python microphone stream

```bash
pip install sounddevice websockets
python examples/python/mic_stream.py \
  --url ws://localhost:8100 \
  --api-key "$SERVICE_API_KEY"
```

The script streams 100 ms blocks, prints partials on one line, and finalises
when you press Ctrl+C. `--device` selects a particular input device.

`sounddevice` needs the PortAudio system library, for example
`sudo apt-get install libportaudio2` on Debian/Ubuntu.

### Python text-to-speech

```bash
pip install httpx
python examples/python/tts_synthesize.py "Hello from VoxStack." \
  --url http://localhost:8100 \
  --voice ryan --output speech.wav
```

Requires a Qwen3-TTS model to be loaded (see `MODEL` above). `--model` can
point at either CustomVoice size; the default follows the served model.

### Voice agent (Pipecat)

The `agent` service (port 8103) runs one Pipecat pipeline per browser
connection: microphone audio goes to the gateway STT endpoint (Voxtral
engine), GPT-4o (`OPENAI_MODEL`, default `gpt-4o`) generates the reply,
and the gateway TTS endpoint (Qwen3-TTS engine) speaks it. Only the LLM
call leaves the box; STT and TTS stay on the LAN. Turn detection uses a
local Silero VAD model (ONNX, CPU).

```bash
./scripts/serve-demos.sh
```

Open <http://localhost:5173/agent.html>, press Talk and speak. The pages warn
when a backend service is unreachable and tell you what to start. The agent
needs `OPENAI_API_KEY` in `.env` plus both engines running; without a key
`/ws` closes immediately with code 1011 and a clear message. The STT/TTS
models follow the engines' served models unless pinned with
`AGENT_STT_MODEL` / `AGENT_TTS_MODEL`.

The agent demo has a voice dropdown listing `AGENT_TTS_VOICES` (comma-separated;
defaults to a known-good voice — only list voices the TTS engine actually
serves, unknown names fail synthesis). The choice is sent per connection as
`?voice=`, so each browser tab can use a different voice without affecting
other sessions. If the engine supports voice cloning, set
`AGENT_VOICE_CLONING=true` and the demo additionally offers recording a
sample, uploaded to `POST /v1/voices` and selectable as `clone:<id>`.

The demo page also opens `GET /events?session=<id>` (server-sent events) with
the same session id it passes as `/ws?session=<id>`. The agent attaches a
Pipecat observer to each pipeline and streams turns, interim transcripts,
streamed LLM tokens and stage states (`user_started`, `transcript`, `token`,
`llm_start/end`, `bot_started/stopped`, throttled `audio` byte counters).
The page renders them as a conversation transcript, a live token stream and
a pipeline diagram whose stages light up (mic → VAD → STT → LLM → TTS →
speaker) with their current state.

### Python file transcription

```bash
pip install httpx
python examples/python/file_transcribe.py recording.mp3 \
  --url http://localhost:8100 \
  --api-key "$SERVICE_API_KEY" \
  --format verbose_json
```

Use `--raw` for headerless 16 kHz PCM16 input.

## Selecting models and running custom engines (factory)

The base Compose stack serves one fixed pair (Voxtral STT + Qwen3-TTS). The
`factory/` module selects any STT/TTS/LLM combination, validates it, and
emits the setup to run it — including the 7 custom harness engines
(faster-whisper, pocket-tts, granite-turboctc, qwen3-asr,
nemotron-streaming, libra-tts, cohere-transcribe), which run one container
each and are reachable through the gateway `/engines/*` proxy:

```bash
PYTHONPATH=. python -m factory list --role stt   # 12 STT entries
PYTHONPATH=. python -m factory ports              # effective host ports
PYTHONPATH=. python -m factory plan --stt <id> --tts <id>   # dry-run
PYTHONPATH=. python -m factory up --stt <id> --tts <id> --out compose.factory.yaml
docker compose -f deploy/compose.yaml -f compose.factory.yaml up -d <service>
```

Custom engines are plain Docker images (`engines/<family>/Dockerfile` +
`server.py` + `capability.json`, canonical ports in `engines/ports.py`).
The factory resolves each family to `docker run` args (correct `-p`
mapping, shared HF weight cache, hub env) or to compose override services.
Run them **strictly sequentially** on a single GPU — the two vLLM residents
hold ~60% + ~18% of VRAM, so on-demand GPU engines (cohere swap-in, cuda
backends) need the residents stopped first. CPU-first engines
(faster-whisper, pocket-tts, granite/qwen3-asr/nemotron on CPU, libra-onnx)
coexist with the residents.

Two top-level knobs keep this robust (see `deploy/.env.example`):

- host-port conflicts: `VOXSTACK_PORT_<FAMILY>=<port>` remaps the host side
  only (container ports never change); pair with the gateway's
  `ENGINE_BASE_URLS='{"<family>": "http://127.0.0.1:<port>"}'` so the
  `/engines/*` proxy follows the remap. Discovered via
  `python -m factory ports`.
- weight downloads: `VOXSTACK_HF_CACHE` (default: named volume
  `voxstack-hf-cache`) is mounted into every custom engine, so re-runs never
  re-download. Gated repos (cohere, pocket) need `HF_TOKEN`.

`scripts/factory_e2e_matrix.py` runs the 6-combo end-to-end matrix
(plan-only by default, `--live --only <name>` for sequential live probes).
Setup-time vs request-time structure is drawn in
`docs/architecture-factory.svg` and `docs/architecture-runtime.svg`;
measured footprints, cold starts and caveats live in
`E2E_SETUP_FINDINGS.md`.

## Testing and linting

The test suite runs against a fake vLLM WebSocket server; no GPU or model is
needed.

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/ruff check app admin agent supervisor factory tests examples/python scripts
.venv/bin/python -m compileall -q app admin agent supervisor factory tests examples/python scripts
```

Coverage (gateway stack: `app`, `admin`, `supervisor`) is measured with
`pytest-cov`, also run in CI (`.github/workflows/ci.yml`). The badge in
`docs/coverage.svg` is generated from a real run — refresh it with:

```bash
.venv/bin/python -m pytest --cov=app --cov=admin --cov=supervisor --cov-report=term -q
```

The Pipecat agent tests need `pipecat-ai` (installed in the agent image, not
the gateway venv): they skip here and run with the agent image's interpreter
(`tests/test_agent.py`, `tests/test_observe.py`, currently 16 passing).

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

### vLLM recipe

The Compose stack uses a unified local image based on
`vllm/vllm-omni:v0.34.0` (override with `VLLM_BASE_IMAGE`) with Voxtral's
audio dependencies and the vLLM-Omni TTS runtime. The Voxtral recipe needs:

- a recent vLLM (the Voxtral realtime recipe requires vLLM 0.20.0 or newer);
- `--tokenizer-mode mistral`;
- `mistral-common[audio]` with its audio dependencies.

The Qwen3-TTS recipe needs the Omni runtime instead: `vllm serve <model>
--omni --trust-remote-code`. The supervisor adds those flags automatically
when `MODEL_FAMILY` is `qwen3-tts`; use `VLLM_EXTRA_ARGS` for extra TTS
flags such as a custom `--deploy-config` stage file.

Inside the container each supervisor starts `vllm serve` with these defaults
(from `.env`), and the dashboard can override them per load. The STT engine
serves Voxtral; the TTS engine replaces the tokenizer/compilation flags with
`--omni --trust-remote-code` and uses its own smaller numeric defaults:

```text
# STT engine (vllm)
--max-model-len 8192
--kv-cache-memory-bytes 5368709120
--gpu-memory-utilization 0.60
--compilation_config '{"cudagraph_mode":"PIECEWISE"}'

# TTS engine (vllm-tts): fused single-stage Omni deployment; the numeric
# knobs become stage overrides on its one stage
--omni --trust-remote-code
--deploy-config .../vllm_omni/deploy/qwen3_tts_fused_single_gpu.yaml
--stage-overrides '{"0": {"max_model_len": 4096, "kv_cache_memory_bytes": 1073741824, "gpu_memory_utilization": 0.18}}'
```

`VLLM_COMPILATION_CONFIG` controls the last flag: leave it empty for the
family default (Voxtral: the `PIECEWISE` cudagraph config shown above;
Qwen3-TTS: no compilation flag), or set it to `null` to omit
`--compilation_config` entirely.

The `--max-model-len`/`--kv-cache-memory-bytes` values are chosen to start on a
24 GB GPU. Raise them when you have more VRAM and need longer sessions.
With both engines on one 24 GB card, the defaults reserve ~60% (STT) +
~18% (fused single-stage TTS), leaving headroom for the desktop and ~2 GiB
of other workloads. The TTS engine uses the fused single-stage Omni
deployment (one memory pool instead of two), so the numeric knobs map
directly onto its stage. If an engine fails to start with "less than
desired GPU memory utilization", lower one of the fractions (or the
KV-cache bytes) and reload just that engine from the dashboard - the other
one keeps serving. Pass --deploy-config in TTS_EXTRA_ARGS to switch the
TTS engine to the two-stage pipeline (its stage 1 keeps a large codec
prefill window, so it needs substantially more VRAM).

### Context length versus audio length

Voxtral consumes roughly one text token per **80 ms** of audio. With the
Compose default `--max-model-len 4096`, the whole request (audio tokens plus
generated output tokens) fits about **5 minutes** of audio. Dense speech
produces more output tokens, so the practical limit can be lower.

The model's own maximum context is 131,072 tokens (roughly three hours), but
serving that on one GPU needs substantially more KV-cache memory. The gateway's
default `MAX_AUDIO_SECONDS=240` is deliberately below the Compose model limit
so requests fail with a clear gateway error before vLLM overflows its context.

If you raise the audio limit, raise `VLLM_MAX_MODEL_LEN` and the KV-cache budget
in `deploy/compose.yaml` too.

### Sessions and throughput

`MAX_SESSIONS` limits concurrent realtime and batch requests at the gateway.
Each realtime session holds one upstream WebSocket. vLLM can batch work
internally, but one Voxtral model instance still has finite GPU memory and
compute. Start with the default of four and tune from `/health`'s
`active_sessions` counter and vLLM metrics.

The batch endpoint also acquires a session slot, so a large upload can briefly
reduce realtime capacity. Busy requests receive `503` after
`SESSION_ACQUIRE_TIMEOUT`; clients should retry with backoff.

### Audio handling

- Streaming does not buffer whole recordings; audio is forwarded in chunks.
- Batch uploads are written to a temporary directory, converted with ffmpeg, then
  removed after the request.
- `MAX_AUDIO_SECONDS` is enforced from the PCM byte count for both paths.
- Uploads are limited by `MAX_UPLOAD_BYTES` while being written, so oversized
  files are rejected without filling the disk.

## Troubleshooting

### `/ready` returns 503 and `/v1/stream` reports "Could not connect to vLLM"

- Check the vLLM container: `docker compose -f deploy/compose.yaml logs vllm`.
- Check `VLLM_BASE_URL`. Inside Compose it must be `http://vllm:8000`; from the
  host it is `http://127.0.0.1:8000`.
- Confirm vLLM itself is healthy: `curl http://localhost:8000/health`.
- If vLLM was started with `--api-key`, set `VLLM_API_KEY` for the gateway.

### The dashboard shows "supervisor offline"

- The supervisor listens on port `8001` inside the vLLM container only. Check
  that the `admin` and `vllm` services are on the same Compose network and that
  `SUPERVISOR_URL` is `http://vllm:8001`.
- If `SUPERVISOR_API_KEY` is set for the supervisor it must match the admin
  container's value, or status/log calls return `401`.
- Confirm the supervisor itself: `docker compose -f deploy/compose.yaml exec vllm python3 -c
  "import urllib.request; print(urllib.request.urlopen('http://localhost:8001/health').read())"`.

### A load from the dashboard fails or times out

- A load stops the old engine and then cold-starts the new one, which can take
  several minutes. Increase `ADMIN_CONTROL_TIMEOUT`/`VLLM_START_TIMEOUT` for slow
  disks or large models.
- Check the live vLLM log panel (or `docker compose -f deploy/compose.yaml logs vllm`). Invalid model
  ids, gated models without `HF_TOKEN`, and out-of-memory errors all appear there.
- `ADMIN_ALLOWED_MODELS` rejects any model not in the list when it is set.
- After a successful load the gateway follows the new model automatically; if you
  run the gateway outside Compose, set `ADMIN_STATE_FILE` to the supervisor's
  state file or update `MODEL` yourself.

### vLLM exits with CUDA out-of-memory

- Lower `VLLM_GPU_MEMORY_UTILIZATION` (for example `0.85`), then
  `VLLM_MAX_MODEL_LEN` (for example `4096`) or `VLLM_KV_CACHE_MEMORY_BYTES`.
- Stop other GPU workloads, including WhisperX, a local LLM server or another
  vLLM instance. Check with `nvidia-smi`.
- The first startup also downloads and compiles; allow several minutes.

### Model download fails or is very slow

- Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) in `.env`.
- Check disk space for the `hf-cache` volume.
- Verify outbound network access to Hugging Face.

### `ffmpeg could not decode the upload`

- Confirm the file has an audio track and is not corrupt.
- Upload raw PCM instead (`audio/pcm` or a `.pcm` file).
- Install ffmpeg on the host if running the gateway outside Docker.

### Browser microphone does not start

- `getUserMedia` requires `https://` or `http://localhost`.
- Grant microphone permission in the browser.
- Do not open `index.html` through `file://`; serve the directory over HTTP.

### `401 Invalid or missing API key`

- Send `Authorization: Bearer <key>` or `X-API-Key: <key>` for HTTP.
- For WebSockets use `?api_key=<key>` or the
  `openai-insecure-api-key.<key>` subprotocol.
- Remember that `openai-insecure-api-key` carries the **service** key when
  `SERVICE_API_KEY` is set.

### `503 Too many active transcription sessions`

- Raise `MAX_SESSIONS` if the GPU has headroom, or retry after a short delay.
- Check `/health` for the current `active_sessions` count.

### `504 Timed out while talking to vLLM`

- Long files need a larger `BATCH_TIMEOUT`.
- Check vLLM logs for queuing, context overflow (`max-model-len`) or GPU errors.
- Lower `MAX_AUDIO_SECONDS` so oversized requests fail fast with `400`.

### No final transcript after a stream ends

- Send `{"type":"input_audio_buffer.commit","final":true}` or
  `{"type":"close"}`, then keep reading until `transcription.done`.
- If the audio limit is reached, the server sends an `error` and finalises
  automatically.
- If vLLM disconnects, the gateway sends an `error` event.

## Repository layout

```text
app/                 FastAPI service
  config.py          environment-backed settings
  auth.py            HTTP/WebSocket authentication
  upstream.py        vLLM realtime WebSocket client
  realtime.py        /v1/realtime and /v1/stream handlers
  batch.py           file transcription through the realtime upstream
  audio.py           upload storage and ffmpeg conversion
  main.py            app factory, routes and lifespan
admin/               admin dashboard service (separate container)
  main.py            status aggregation and control forwarding
  metrics.py         Prometheus parser / vLLM metric summary
  catalog.py         curated multi-model catalog (Voxtral + Qwen3-TTS)
  config.py          admin settings
  static/            vanilla HTML/CSS/JS dashboard
agent/               Pipecat voice-agent service (port 8103)
  pipeline.py        per-connection STT → LLM → TTS pipeline
  services.py        gateway-backed STT/TTS Pipecat services
  config.py          agent settings (models, voices, prompt)
factory/             model selection + service orchestration (stdlib-only)
  catalog.py         unified registry (all STT/TTS families + metadata)
  controller.py      Selection validate → plan → apply
  runtimes.py        vLLM/vLLM-Omni drivers (supervisor-backed)
  services/          descriptors, docker manager, GPU arbiter, state
  compose.py         compose.factory.yaml generator
  admin_bridge.py    POST /api/models/plan backend
  cli.py             python -m factory list|ports|plan|up|services|active
  ports.py           canonical ports + VOXSTACK_PORT_* overrides
  cache.py           shared HF cache (VOXSTACK_HF_CACHE)
supervisor/          stdlib-only process supervisor (inside the vLLM container)
  supervisor.py      owns `vllm serve`, control API on port 8001
engines/             custom engine images (Dockerfile + server + capability.json)
  ports.py           single source of truth for every port
  harness/           shared FastAPI serving layer for custom engines
tests/               fake-vLLM, fake-supervisor integration tests
examples/python/     microphone and file clients
examples/browser/    standalone browser demos (STT, TTS, voice agent)
scripts/             serve-demos.sh + factory_e2e_matrix.py (sequential e2e)
deploy/              serving setup (run `docker compose -f deploy/compose.yaml up`)
  compose.yaml       vLLM + vLLM-TTS + API + admin stack
  Dockerfile         API image (includes ffmpeg)
  Dockerfile.vllm    unified vLLM-Omni image + supervisor (Voxtral + Qwen3-TTS)
  Dockerfile.admin   lightweight admin controller image
  Dockerfile.agent   Pipecat voice-agent image
  requirements*.txt  per-service Python dependencies
  .env.example       copy to `.env` at the repo root to configure the stack
spikes/              time-boxed experiments (question, harness, results); never
                     imported by serving code — see spikes/README.md
docs/                architecture.svg (stack) + architecture-engines.svg (engines)
                     + architecture-factory.svg (setup-time) + architecture-runtime.svg (voice loop)
E2E_SETUP_FINDINGS.md  measured footprints, cold starts, setup caveats
.opencode/skills/voxstack-e2e/  setup + debug skill (workflows, playbook)
```

The `speech_transcription` entry in this directory is a symlink to the original
reference application used to develop the recipe. It is not modified by this
service.
