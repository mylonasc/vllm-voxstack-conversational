# VoxStack E2E findings

## TUI mixed gateway deployment (PR #77)

- Applied the TUI's Compose recipe in `voxstack-tui-acceptance` with Kyutai
  `kyutai/stt-1b-en_fr-trfs` on CPU and `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
  on CUDA (RTX 4090). Used a freshly built gateway image, prebuilt engine
  images, warm weights, and loopback port 18100. The first offline attempt
  copied the Qwen snapshot without two shared blob targets; copying the
  referenced blobs into the test cache fixed startup.
- `/engines` reported both exact model IDs ready. The TUI showed Kyutai as
  `custom-harness/cpu` and Qwen as `vllm-omni/cuda`, both with default
  bindings. A WAV upload returned “Good evening. Your table for two is ready.”
  Qwen returned a non-silent 24 kHz WAV of 67,200 frames using `ryan`.
- Stopped only Kyutai via the TUI store's exact-container action. Inventory
  reported STT unavailable; the same Qwen container remained ready and
  returned another non-silent 24 kHz WAV (65,280 frames).
- Removed the acceptance project's containers, network, and volumes. The
  stopped `voxstral-services` project and its volumes were left intact.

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

## CPU speech-stack acceptance (#66)

- The factory-generated CPU stack started Qwen3-ASR 1.7B and Libra-TTS with
  both residents absent. Gateway readiness and exact model identities passed;
  the public speech routes transcribed the greeting and returned a decodable,
  non-silent WAV.
- The pinned Pipecat `OpenAIResponsesLLMService` uses WebSocket transport.
  Setting `OPENAI_BASE_URL` alone does not redirect it to an HTTP/SSE stub.
  The acceptance runner points only the test instance's WebSocket at its
  loopback stub, without changing the production LLM integration.
- With that stub, the real Pipecat turn passed: audio sent over the agent
  WebSocket reached the local LLM as the expected transcript, and the agent
  returned non-silent PCM synthesized by Libra. The cached-weight run passed
  in 33 seconds. Test containers, network, and temporary images were removed;
  the shared weight cache was preserved and no GPU engines were started.

## Per-session speech selection (#68)

- Re-ran the cached CPU acceptance with explicit Qwen3-ASR and Libra
  engine/model selectors and the `nina` voice. A stale model assertion
  closed with 1008 before a pipeline was started; a valid session completed
  a real Pipecat turn. Chromium coverage with a mocked gateway verified
  selection changes and the exact WebSocket query.

## Owned CPU Compose switch (#69)

- An isolated project started Qwen3-ASR 1.7B and Libra-TTS, then switched
  to Libra alone. Both transitions passed gateway readiness and exact-model
  verification. Qwen's old container was removed only after the replacement
  inventory passed. The opt-in Docker regression completed in 34 seconds.
- The switch rejects resident and GPU-attached containers. No GPU or other
  project was touched; the test resources were removed and the existing
  shared weight cache was kept. GPU transition automation remains unverified
  and is not enabled by this command.
