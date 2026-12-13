# VoxStack E2E findings

## Factory launch resolution (#60)

- Rebuilt `engines/qwen3-asr/Dockerfile` and started one standalone CPU
  container with the factory's resolved Qwen3-ASR 1.7B recipe. `/ready` and
  `/v1/models` passed, a check for the wrong 0.6B ID failed as expected, and
  a WAV upload transcribed “Good evening. Your table for two is ready.”
- The first offline attempt at 0.6B could not load its config because the
  shared cache only had 1.7B. Offline tests still cover the exact 0.6B env and
  rendered Compose config. Both probe containers were removed.
- No GPU engine was started: another application had an active CUDA
  process. CUDA reservation and device-policy parity were tested offline;
  live CUDA and the gateway/Pipecat acceptance run are not covered here.

## CPU app image boot (#65)

- Built both app Dockerfiles and booted them one at a time with no source
  mounts, no published ports, and Docker's `none` network. Admin and agent
  returned `status: ok`. Admin planned Qwen3-ASR 0.6B as an exact CPU
  `start_service` action with no supervisor running.
- The two opt-in Docker tests passed; their containers and temporary image
  tags were removed. No speech engine, LLM call, or GPU was used.
