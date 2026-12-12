# Libra-TTS serving image (CUDA graphs or ONNX).
#
# Ekam/Libra-TTS ships as a Python library only. Install source (verified
# 2026-12-10 on the official model card):
#   pip install "libra-tts[ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
# torch cu126 first (a plain pip torch has no GPU support there).
# LIBRA_BACKEND=cuda (default, ~3 GB VRAM, lock-serialized) or onnx
# (CPU, --threads; delivery chunking either way, never native streaming).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git cmake build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/libra

RUN python -m pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir \
    "libra-tts[ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip" \
    numpy fastapi "uvicorn[standard]" onnxruntime python-multipart

COPY engines/libra-tts/server.py engines/libra-tts/capability.json ./
COPY engines/harness ./harness

EXPOSE 8005
ENV LIBRA_BACKEND=cuda \
    LIBRA_THREADS=16 \
    LIBRA_PORT=8005

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=5m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8005/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --backend \"$LIBRA_BACKEND\" --threads \"$LIBRA_THREADS\" --port \"$LIBRA_PORT\""]
