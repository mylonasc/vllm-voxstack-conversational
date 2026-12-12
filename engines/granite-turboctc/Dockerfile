# Granite TurboCTC serving image (transformers, device-flexible).
#
# ibm-granite/granite-speech-5.0-470m-turboctc via AutoModelForCTC (greedy,
# deterministic). No upstream server; packages spikes/004-granite-stt/server.py.
# torch CUDA build runs on CPU-only hosts too (falls back to CPU); DEVICE
# picks cuda (default, float16) or cpu (float32).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/granite

RUN python -m pip install --no-cache-dir \
    torch torchaudio --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir \
    "transformers>=4.45" numpy soundfile librosa fastapi "uvicorn[standard]" python-multipart

COPY engines/granite-turboctc/server.py engines/granite-turboctc/capability.json ./
COPY spikes/004-granite-stt/wavutil.py ./
COPY engines/harness ./harness

EXPOSE 8007
# CPU-only hosts: GRANITE_DEVICE=cpu requires GRANITE_DTYPE=float32.
ENV GRANITE_DEVICE=cuda \
    GRANITE_DTYPE=float16 \
    GRANITE_PORT=8007

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=5m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8007/health', timeout=5).read()"

CMD ["sh", "-c", "python3 server.py --device \"$GRANITE_DEVICE\" --dtype \"$GRANITE_DTYPE\" --port \"$GRANITE_PORT\""]
