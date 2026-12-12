# Engine run recipes (sequential — one at a time)

Conventions: image tag `engines/<family>` (retagged local build), shared cache
`VOXSTACK_HF_CACHE` (default volume `voxstack-hf-cache`, see `factory/cache.py`),
always `export HF_TOKEN=…` from `~/.cache/huggingface/stored_tokens` (never print it),
`extra_env` per engine below, wait on `GET :<host-port>/ready` → `{"status":"ready"}`.

Test clip: `spikes/006-pocket-tts/results/voices/pocket-en-cpu/en-greeting.wav`
(24 kHz WAV; harness servers accept WAV; resample to 16 kHz PCM only for the
agent WS or raw-PCM adapters).

## faster-whisper (STT, CPU, :8019) — cheapest smoke test

```bash
docker build -f engines/faster-whisper/Dockerfile -t voxstack-faster-whisper:local . \
&& docker tag voxstack-faster-whisper:local engines/faster-whisper
# env: WHISPER_MODEL_SIZE=tiny (smoke) | base (catalog), WHISPER_DEVICE=cpu, WHISPER_COMPUTE_TYPE=int8
# probe: POST :8019/v1/audio/transcriptions (multipart file audio/wav, data response_format=json)
```

## pocket-tts (TTS, CPU, :8016) — light build, gated weights

```bash
docker build -f engines/pocket-tts/Dockerfile -t voxstack-pocket-tts:local . \
&& docker tag voxstack-pocket-tts:local engines/pocket-tts
# env: POCKET_DEVICE=cpu (+ HF_TOKEN, gated kyutai/pocket-tts)
# probe: POST :8016/v1/audio/speech {"input": "...", "voice": "anna"} -> audio/wav
```

## granite-turboctc (STT, CPU, :8007 — conflicts with `my_telebot` on this host!)

```bash
export VOXSTACK_PORT_GRANITE_TURBOCTC=8022   # dodge the 8007 occupant; container port stays 8007
docker build -f engines/granite-turboctc/Dockerfile -t voxstack-granite-turboctc:local . \
&& docker tag voxstack-granite-turboctc:local engines/granite-turboctc
# env: GRANITE_DEVICE=cpu GRANITE_DTYPE=float32 (cpu REQUIRES float32) + HF_TOKEN
# probe: POST :8022/v1/audio/transcriptions (multipart WAV)
```

## qwen3-asr (STT, CPU, :8012)

```bash
docker build -f engines/qwen3-asr/Dockerfile -t voxstack-qwen3-asr:local . \
&& docker tag voxstack-qwen3-asr:local engines/qwen3-asr
# env: QWEN_ASR_DEVICE=cpu QWEN_ASR_DTYPE=float32 QWEN_ASR_MODEL_ID=Qwen/Qwen3-ASR-1.7B-hf + HF_TOKEN
# probe: POST :8012/v1/audio/transcriptions (multipart WAV)
```

## nemotron-streaming (STT, CPU, :8018)

```bash
docker build -f engines/nemotron-streaming/Dockerfile -t voxstack-nemotron-streaming:local . \
&& docker tag voxstack-nemotron-streaming:local engines/nemotron-streaming
# env: NEMOTRON_DEVICE=cpu + HF_TOKEN
# probe: POST :8018/v1/audio/transcriptions (multipart WAV); expect possibly
# truncated tails on short clips (chunker artifact, verify before trusting)
```

## libra-tts (TTS, onnx CPU, :8005)

```bash
docker build -f engines/libra-tts/Dockerfile -t voxstack-libra-tts:local . \
&& docker tag voxstack-libra-tts:local engines/libra-tts
# env: LIBRA_BACKEND=onnx LIBRA_THREADS=16 (cuda backend wants ~3 GB VRAM) + HF_TOKEN
# probe: POST :8005/v1/audio/speech {"input": "...", "voice": "nina", "language": "en"} -> audio/wav
# note: language is REQUIRED; warmup uses voice nina + en
```

## cohere-transcribe (STT, exclusive vLLM, :8021) — needs the residents STOPPED

```bash
docker compose -f deploy/compose.yaml --project-name voxstral-services stop  # free the GPU
docker build -f engines/cohere-transcribe/Dockerfile -t voxstack-cohere-transcribe:local . \
&& docker tag voxstack-cohere-transcribe:local engines/cohere-transcribe
docker run -d --name voxstack-cohere --gpus all -p 8021:8000 \
  -e HF_TOKEN="$HF_TOKEN" -e HF_HOME=/cache/huggingface \
  -v voxstack-hf-cache:/cache/huggingface engines/cohere-transcribe
# verify FIRST: curl :8021/v1/models must list CohereLabs/cohere-transcribe-2.0-vllm
# probe: POST :8021/v1/audio/transcriptions with REAL WAV (server rejects raw PCM),
#   data model=CohereLabs/cohere-transcribe-2.0-vllm response_format=verbose_json
# teardown: docker stop voxstack-cohere && docker rm -f voxstack-cohere
# restore: docker compose -f deploy/compose.yaml --project-name voxstral-services start
```

## Resident pair via compose (C1 voice stack)

```bash
docker compose -f deploy/compose.yaml --project-name voxstral-services up -d   # warm volumes
curl -s http://127.0.0.1:8100/ready                       # gateway (gates on vLLM /health)
curl -s http://127.0.0.1:8101/api/status                  # supervisor phases per engine
curl -s http://127.0.0.1:8103/health                      # agent (openai_configured:true)
# STT: POST :8100/v1/audio/transcriptions (multipart)
# TTS: POST :8100/v1/audio/speech {"input","voice","model"} (model defaults to served)
# agent WS: ws://127.0.0.1:8103/ws?session=<id>, 16 kHz PCM16 binary in/out
```
