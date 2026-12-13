# Kyutai delayed-streams STT serving image (transformers, device-flexible).
#
# kyutai/stt-1b-en_fr-trfs (1B, EN+FR, 0.5s delay, CC-BY-4.0) via
# KyutaiSpeechToTextForConditionalGeneration; 2.6b-en-trfs (EN-only,
# 2.5s delay) loads as an accuracy anchor. CPU path is first-class
# (float32), not a fallback: same image, DEVICE=cpu.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/kyutai-stt

RUN python -m pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir \
    "transformers>=4.53" accelerate numpy soundfile librosa fastapi "uvicorn[standard]" python-multipart

COPY engines/kyutai-stt/server.py engines/kyutai-stt/capability.json ./
COPY engines/harness ./harness

EXPOSE 8022
ENV KYUTAI_MODEL_ID=kyutai/stt-1b-en_fr-trfs \
    KYUTAI_DEVICE=cuda \
    KYUTAI_DTYPE=bfloat16 \
    KYUTAI_PORT=8022

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=10m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8022/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --model-id \"$KYUTAI_MODEL_ID\" --device \"$KYUTAI_DEVICE\" --dtype \"$KYUTAI_DTYPE\" --port \"$KYUTAI_PORT\""]
