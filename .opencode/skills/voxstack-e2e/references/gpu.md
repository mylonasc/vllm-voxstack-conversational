# GPU discipline (single RTX 4090 24 GB)

Baseline with nothing running: ~1.7 GB (desktop + pre-existing `docling-serve`).

## Measured footprints

| Resident | Setting | Holds |
|---|---|---|
| Voxtral STT (vllm) | `gpu 0.60` | ~15.6 GB |
| Qwen3-TTS 0.6B (vllm-tts, fused 1-stage) | `gpu 0.18` + 1 GB KV | ~6.1 GB at init |
| System + docling | — | ~1.7 GB |

Total co-running ≈ 23.4/24 GB. **Margin is ~0.5 GB: the pair starts only by
allocator luck.** Symptoms of losing the race: TTS
`torch.OutOfMemoryError … 35 MB free`, orchestrator `Failed core proc(s): {}`,
supervisor phase `error`.

## Rules

1. **One GPU consumer at a time, always.** Custom CPU engines may co-run with
   the residents; anything with `--gpus` (cohere swap-in, cuda backends,
   1.7B TTS experiments) requires the other side stopped first.
2. **Qwen3-TTS 1.7B never fits next to the STT resident** — not at defaults,
   not at `gpu 0.28 + 2 GB KV`. Test it only with STT stopped.
3. **Stop order for swap-ins**: `compose stop` (keeps containers) or `compose
   down` (full reset — prefer this when VRAM behavior is suspect, e.g. after
   failed loads; zombies/defunct core procs have pinned memory before).
4. **Verify the baseline**: `nvidia-smi` must show ~1.7 GB before a clean
   boot attempt. Strays to hunt: exited-but-present containers holding ports,
   `timeout`-killed `docker run` clients (container keeps running — `rm -f`),
   defunct `VLLM::StageEngi` processes after SIGKILLed loads.

## Recovery ladder (TTS OOM / phase=error)

1. `curl :8101/api/logs?engine=tts&lines=40` — confirm OOM vs other cause.
2. Full reset: `compose down`, check `nvidia-smi` ≈ 1.7 GB, fresh `up -d`.
3. Still failing? Start TTS with STT stopped:
   `compose stop vllm`, then admin `POST /api/models/restart {"engine":"tts"}`.
   Ready-alone proves contention, not corruption.
4. Last resort: host reboot (GPU state survives container teardown in rare
   cases). Never reboot without user confirmation — other services share it.

Proven in live runs: all six custom engines downloaded weights once into
`voxstack-hf-cache` and reused them across rebuilds and restarts with no
re-downloads. (The `expandable_segments` hint occasionally embedded in
PyTorch OOM text signals fragmentation — still reboot the *stack*, not
the host.)

## Swap-in / swap-out template (cohere example)

```bash
docker compose -f deploy/compose.yaml --project-name voxstral-services stop
# ... run exclusive engine, probe, stop + rm it ...
docker compose -f deploy/compose.yaml --project-name voxstral-services start
# poll admin /api/status until supervisor phases are ready/ready
```
