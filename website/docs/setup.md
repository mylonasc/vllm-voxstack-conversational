---
title: Setup, configuration & running
sidebar_position: 3
---

# Setup

## Requirements

- Linux host with an NVIDIA GPU and recent drivers.
- Docker with the NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia-smi` should work).
- Enough disk for the vLLM image and model weights; a Hugging Face token
  raises download limits (some weights are gated).

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Configure

Everything is environment variables in `.env` (copied from
`deploy/.env.example`). The settings that matter most:

**Engines** — what each vLLM process serves:

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL` | `mistralai/Voxtral-Mini-4B-Realtime-2602` | STT model id |
| `MODEL_FAMILY` | `auto` | `auto`, `voxtral` or `qwen3-tts` |
| `TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | TTS model id |
| `TTS_MODEL_FAMILY` | `qwen3-tts` | TTS serving family |
| `TTS_GPU_MEMORY_UTILIZATION` | `0.18` | TTS engine GPU fraction (keep the two engines' sum below VRAM) |

**Gateway** (`api`, :8100):

| Variable | Default | Description |
| --- | --- | --- |
| `SERVICE_API_KEY` | unset | Enables API-key auth when set |
| `MAX_SESSIONS` | `4` | Concurrent realtime + batch sessions |
| `MAX_AUDIO_SECONDS` | `600` | Per-session/upload audio limit (`0` disables) |
| `VLLM_TTS_BASE_URL` | unset (falls back to STT engine) | Separate TTS engine URL (compose: `http://vllm-tts:8000`) |

**Admin dashboard** (`admin`, :8101):

| Variable | Default | Description |
| --- | --- | --- |
| `ADMIN_API_KEY` | unset | Requires a key on every `/api/*` request |
| `GATEWAY_INVENTORY_URL` | `http://api:8100` in Compose; unset for standalone admin | Server-side gateway base URL used by admin for observed engine status |
| `GATEWAY_INVENTORY_API_KEY` | `SERVICE_API_KEY` in Compose | Credential for server-side inventory requests; not returned to the browser |
| `GATEWAY_PUBLIC_URL` | `http://127.0.0.1:8100` | Browser-reachable gateway URL for dashboard links |
| `AGENT_PUBLIC_URL` | `http://127.0.0.1:8103` | Browser-reachable agent URL for dashboard links |
| `DEMOS_PUBLIC_URL` | `http://127.0.0.1:5173` | Demo server URL; unset hides demo links |

**Voice agent** (`agent`, :8103) — see [Voice agent](./agent):

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | unset | **Required** — without it `/ws` closes with code 1011 |
| `OPENAI_MODEL` | `gpt-4o` | LLM for replies |
| `AGENT_TTS_VOICE` | `ryan` | Qwen3-TTS CustomVoice name for replies |
| `AGENT_TTS_VOICES` | `ryan` | Comma-separated voice catalog for the UI dropdown |
| `AGENT_VOICE_CLONING` | unset | Set to `true` for cloning-capable engines (enables sample recording) |
| `AGENT_STT_MODEL` / `AGENT_TTS_MODEL` | unset (follow the engines) | Pin STT/TTS models instead of following admin switches |

The full variable list lives in `deploy/.env.example`.

## Run

```bash
cp deploy/.env.example .env   # optional; edit SERVICE_API_KEY, HF token, etc.
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml logs -f vllm api admin
```

- Gateway health/readiness: `curl localhost:8100/health`, `curl localhost:8100/ready`.
- Dashboard: `http://localhost:8101` — models, metrics, logs, and one-click
  engine switches (STT ↔ TTS engines reload independently).
- Demos: `./scripts/serve-demos.sh`, then open
  `http://localhost:5173/agent.html`, press Talk and speak (needs
  `OPENAI_API_KEY` plus both engines running).
- Transcribe a file:
  `curl -F model= -F language=en -F file=@speech.wav http://localhost:8100/v1/audio/transcriptions`.
- Stop one engine to free the GPU: dashboard Unload, or
  `POST /api/models/unload` with `{"engine":"tts"}`.

`ADMIN_ALLOWED_MODELS` optionally restricts which Hugging Face ids the
dashboard may load. Keep `ADMIN_BIND=127.0.0.1` unless the dashboard sits
behind a trusted proxy/VPN, and set `ADMIN_API_KEY` if you expose it.

## Beyond the base pair

The base stack serves one fixed model pair. To run any other STT/TTS
combination or the custom harness engines (one container each, GPU-safe
sequencing, shared weight cache), see [Model selection &
custom engines](./factory). For VRAM budgets, co-run rules and OOM
recovery, see [Operations & GPU discipline](./operations).
