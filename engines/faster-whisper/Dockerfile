# faster-whisper baseline serving image (EIFN-06).
#
# Established WER baseline: CTranslate2 Whisper (MIT), CPU-friendly.
# The companion server.py wraps WhisperModel.transcribe in the OpenAI
# transcriptions contract. Concurrency behavior is unverified — certify
# under load in EIFN-09 before claiming shared-server at scale.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/whisper

RUN python -m pip install --no-cache-dir "faster-whisper" "av>=11,<14" fastapi "uvicorn[standard]" python-multipart
# NOTE: av>=14 removed av.open(metadata_errors=...), which faster-whisper
# 1.2.1 still passes (verified: av 19 fails, av 13 works). Keep the <14 cap
# until faster-whisper releases a compatible version.

COPY engines/faster-whisper/server.py engines/faster-whisper/capability.json ./
COPY engines/harness ./harness

EXPOSE 8019
ENV WHISPER_MODEL_SIZE=base \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE_TYPE=int8 \
    WHISPER_PORT=8019

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=5m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8019/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --model-size \"$WHISPER_MODEL_SIZE\" --device \"$WHISPER_DEVICE\" --compute-type \"$WHISPER_COMPUTE_TYPE\" --port \"$WHISPER_PORT\""]
