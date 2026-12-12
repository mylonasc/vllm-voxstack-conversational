# Nemotron streaming ASR serving image (transformers, single-lane).
#
# nvidia/nemotron-speech-streaming-en-0.6b via AutoModelForRNNT with the
# cache-aware streaming path (chunk_ms knob). The inference path keeps
# generate state on the model object: the server serializes with a lock,
# so scale by replicas, never threads.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/nemotron

RUN python -m pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir \
    "transformers>=5.13" accelerate numpy soundfile librosa fastapi "uvicorn[standard]" python-multipart

COPY engines/nemotron-streaming/server.py engines/nemotron-streaming/capability.json ./
COPY engines/harness ./harness

EXPOSE 8018
ENV NEMOTRON_DEVICE=cuda \
    NEMOTRON_PORT=8018

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=5m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8018/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --device \"$NEMOTRON_DEVICE\" --port \"$NEMOTRON_PORT\""]
