---
title: Getting started
---

# VoxStack

**VoxStack is an actively developed experiment in self-hosting TTS/STT and
agent backends for speech-enabled agents.** Everything except the LLM call
runs locally: a FastAPI gateway fronts speech models served by
[vLLM](https://github.com/vllm-project/vllm) — Voxtral realtime transcription
and Qwen3-TTS synthesis — with a Pipecat voice agent on top and an admin
dashboard for engine metrics and model switching.

vLLM serves exactly one model per process, so the stack runs two engines:
`vllm` (Voxtral STT, port 8000) and `vllm-tts` (Qwen3-TTS, port 8002). Each
engine is chosen through container parameters and can be reloaded
independently from the admin dashboard.

## Quick start

Requirements: Linux host with an NVIDIA GPU, Docker with the NVIDIA Container
Toolkit, and disk for the vLLM image and weights.

```bash
cp deploy/.env.example .env   # optional: SERVICE_API_KEY, HF token, etc.
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml logs -f vllm api admin
```

| Service | URL | Purpose |
| --- | --- | --- |
| Gateway | `http://localhost:8100` ([docs](http://localhost:8100/docs)) | STT/TTS endpoints, OpenAI-compatible |
| Admin | `http://localhost:8101` | Engine metrics, model switching, [demo links](/spikes/voices) |
| Voice agent | `http://localhost:8103` | Pipecat pipeline (`/ws` + `/events`) |
| Demos | `http://localhost:5173` | Standalone STT / TTS / agent browser clients |

Try the pipeline: serve `examples/browser` over HTTP, open `agent.html`,
press Talk and speak — microphone audio flows through gateway STT, GPT-4o,
and gateway TTS back to your speakers.

## Repository layout

- `deploy/` — serving setup: compose file, Dockerfiles, per-service requirements.
- `app/`, `apps/admin/`, `apps/agent/`, `apps/supervisor/` — gateway, dashboard, agent, vLLM supervisor.
- `spikes/` — time-boxed model benchmarks. Each spike is self-contained
  (harness, results JSON, write-up) and never imported by serving code.
  Start at [Spikes](./spikes).

## Reproducing a spike

Each spike documents its exact commands; the pattern is always:

```bash
python spikes/00N-name/fetch_eval.py   # build the eval set (audio is git-ignored)
python spikes/00N-name/bench_*.py --json-out spikes/00N-name/results/run.json
```
