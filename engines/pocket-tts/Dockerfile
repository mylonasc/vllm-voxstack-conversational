# Pocket TTS serving image (EIFN-05 custom-service pattern)
#
# CPU-first by design: Kyutai pocket-tts (CC-BY-4.0, 100M) streams tokens on
# CPU with TTFA ~81 ms. The spike server (spikes/006-pocket-tts/server.py)
# wraps generate_audio_stream in the SSE contract adapters/pocket.py speaks,
# holding a process-wide lock because upstream is not thread-safe.
#
# Gated weights: accept the model license and provide a token with read
# access before download; the capability record surfaces the license and
# gating before download, not after.
ARG POCKET_BASE_IMAGE=python:3.12-slim
FROM ${POCKET_BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/pocket

RUN python -m pip install --no-cache-dir \
    "pocket-tts==4.0.1" \
    numpy fastapi "uvicorn[standard]"

COPY engines/pocket-tts/server.py engines/pocket-tts/capability.json ./
COPY engines/harness ./harness

EXPOSE 8016
ENV POCKET_LANGUAGE=english \
    POCKET_PORT=8016

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=2m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8016/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --language \"$POCKET_LANGUAGE\" --port \"$POCKET_PORT\""]
