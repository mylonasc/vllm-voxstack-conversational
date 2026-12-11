# Qwen3-ASR serving image (transformers, device-flexible).
#
# Qwen3-ASR (default 1.7B; 0.6B also loads in the stack vLLM-Omni image)
# via AutoModelForMultimodalLM. No upstream server; packages
# spikes/005-qwen3-asr/server.py. torch CUDA build falls back to CPU-only
# hosts; use float32 with DEVICE=cpu.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/qwen3-asr

RUN python -m pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir \
    "transformers>=4.50" numpy soundfile librosa accelerate fastapi "uvicorn[standard]" python-multipart

COPY engines/qwen3-asr/server.py engines/qwen3-asr/capability.json ./
COPY engines/harness ./harness

EXPOSE 8012
ENV QWEN_ASR_MODEL_ID=Qwen/Qwen3-ASR-1.7B-hf \
    QWEN_ASR_DEVICE=cuda \
    QWEN_ASR_DTYPE=bfloat16 \
    QWEN_ASR_PORT=8012

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=10m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8012/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --model-id \"$QWEN_ASR_MODEL_ID\" --device \"$QWEN_ASR_DEVICE\" --dtype \"$QWEN_ASR_DTYPE\" --port \"$QWEN_ASR_PORT\""]
