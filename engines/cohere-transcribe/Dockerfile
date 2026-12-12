# Cohere Transcribe 2.0 serving image (EIFN-04 custom-service pattern)
#
# Per-family Dockerfile: the Cohere engine needs its own vLLM image
# (vllm-openai with the Cohere ASR plugin), not the stack's vLLM-Omni base.
# The contract is runtime-agnostic; the image is a per-family detail recorded
# in the capability provenance (see app/adapters/cohere.py).
#
# Provenance: (repo=CohereLabs/cohere-transcribe-2.0-vllm, image=
# vllm/vllm-openai:cohere-asr-v2). GGUF parity note: cstr/cohere-transcribe-
# 2.0-GGUF (Q8_0) was transcript-identical to BF16 on the 42-clip spike set.
ARG COHERE_BASE_IMAGE=vllm/vllm-openai:cohere-asr-v2
FROM ${COHERE_BASE_IMAGE}

EXPOSE 8000

# Spike-002 flags: 0.7 GPU util, wide batching for offline throughput.
# NOTE: the base image sets ENTRYPOINT ["vllm", "serve"], so CMD must be
# the model + flags (appended to the entrypoint), not a shell command.
ENV MODEL=CohereLabs/cohere-transcribe-2.0-vllm

HEALTHCHECK --interval=30s --timeout=10s --retries=20 --start-period=5m \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5).read()"

CMD ["CohereLabs/cohere-transcribe-2.0-vllm", "--host", "0.0.0.0", "--port", "8000", "--gpu-memory-utilization", "0.7", "--max-num-seqs", "256", "--max-num-batched-tokens", "16384"]
