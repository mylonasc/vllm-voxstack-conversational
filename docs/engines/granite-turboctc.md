# Granite TurboCTC (batch STT)

IBM Granite 470M CTC model: greedy deterministic decoding (CPU and GPU
transcripts identical), punctuated output. No upstream server exists; the
spike defines one around `AutoModelForCTC`.

- **Contract:** `transcribe-batch`; `partials: none`; no word timestamps from
  this path (needs `audio.cpp`); 7 declared languages (`en,de,es,fr,it,pt,nl`).
- **Streaming:** DIY block-chunked prefix decoding gives first partials in
  ~8 ms on GPU, but partial *stability* is unevaluated — undeclared until
  proven.
- **Serving:** `engines/granite-turboctc/Dockerfile` (transformers, `DEVICE=cuda|cpu`).
- **Adapter:** `granite-ctc` (`app/adapters/granite.py`).
- **License:** Apache-2.0.
- **Evidence:** spike 004.
- **Links:** [Hugging Face](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
