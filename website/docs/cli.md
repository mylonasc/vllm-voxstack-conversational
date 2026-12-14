---
title: Factory CLI reference
---

# Factory CLI reference

`python -m factory` inspects the model catalog, validates selections and
emits Compose overrides — all offline (no docker, no models, no GPU).
`services` prints static descriptors and `plan` is pure validate + plan.
Tabular output aligns columns; long values truncate with `…` (middle for
model ids, end for prose) — full values are one `get`/`status` away.

Exit codes: **0** success, **2** usage or validation failure (`main` never
raises; errors go to stderr).

## factory list

```bash
python -m factory list [--role stt|tts|llm] [--compatible-only]
```

One line per catalog model: `id | role | runtime | params | license`.

## factory get

```bash
python -m factory get <model-id>
```

Full entry: role, runtime, family, params, size, license, languages,
voices, streaming, gateway compatibility, and the serving record
(image, ports, GPU class). Unknown id → exit 2.

## factory plan

```bash
python -m factory plan [--stt ID] [--tts ID] [--llm MODEL] \
  [--stt-device auto|cpu|cuda] [--tts-device auto|cpu|cuda] [--dry-run] [--apply]
```

Validates the selection and prints ordered actions
(`stop_service → supervisor_load → start_service → wait_ready`). Defaults
to the resident pair (Voxtral STT + Qwen3-TTS 0.6B). `--apply` applies via
the in-memory `FakeBackend` (still offline); `--dry-run` is an accepted
no-op. Conflicting exclusive-GPU requests fail with `engine_overloaded`.

## factory services

```bash
python -m factory services list
python -m factory services status <family>
python -m factory services logs <family> [--tail N]
```

Ports/URLs/health endpoints per serving family (offline, no docker
probe). Unknown family → exit 2.

## factory active

```bash
python -m factory active [--desired-path PATH]
```

Prints the merged live selection (desired-state file, live supervisor
status, gateway, agent settings; compiled-in defaults offline). Never
raises — missing files fall back to defaults.

## factory ports

```bash
python -m factory ports [--family FAMILY]
```

Effective host ports: canonical `engines/ports.py` values plus
`VOXSTACK_PORT_<FAMILY>` overrides, with the override env name shown.

## factory up

```bash
python -m factory up [--stt ID] [--tts ID] [--llm MODEL] \
  [--stt-device auto|cpu|cuda] [--tts-device auto|cpu|cuda] \
  [--out compose.factory.yaml] [--dry-run]
```

Validates, then writes a `docker compose -f deploy/compose.yaml -f <out>
up -d <service>` override (vLLM `MODEL`/`MODEL_FAMILY` env plus custom
services with ports, shared cache volume, GPU reservations). `--dry-run`
prints the YAML instead of writing. Invalid selection → exit 2.

## factory tui

```bash
python -m factory tui [--state-path PATH] [--refresh SECONDS]
# or: python -m factory.tui [...]
```

Interactive service console (needs a terminal): live engine + compose-stack
status, start/stop/restart with device and model choice, log viewer,
selection editing with plan preview and override writer. `q` quits,
`1/2/3/4` switch between STT, TTS, Stack and Config. No terminal → exit 2.
