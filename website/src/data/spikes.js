// Per-spike result tables, transcribed from spikes/*/README.md.
// Column values are display strings; numeric columns sort by leading number.

export const cols001engine = [
  { key: "backend", label: "Backend" },
  { key: "c", label: "c", numeric: true },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "ttfaP50", label: "TTFA p50", numeric: true },
  { key: "ttfaP95", label: "TTFA p95", numeric: true },
  { key: "e2eP50", label: "E2E p50", numeric: true },
  { key: "e2eP95", label: "E2E p95", numeric: true },
];

export const rows001engine = [
  { backend: "vLLM buffered (current)", c: "1", ok: "12/12", reqs: "1.16", rtf: "13.3x", ttfaP50: "736", ttfaP95: "1673", e2eP50: "736", e2eP95: "1674" },
  { backend: "vLLM buffered (current)", c: "2", ok: "12/12", reqs: "2.02", rtf: "22.4x", ttfaP50: "772", ttfaP95: "1587", e2eP50: "772", e2eP95: "1588" },
  { backend: "vLLM buffered (current)", c: "4", ok: "12/12", reqs: "2.02", rtf: "22.7x", ttfaP50: "1581", ttfaP95: "3670", e2eP50: "1581", e2eP95: "3671" },
  { backend: "vLLM SSE", c: "1", ok: "12/12", reqs: "1.34", rtf: "13.8x", ttfaP50: "15", ttfaP95: "16", e2eP50: "661", e2eP95: "1345" },
  { backend: "vLLM SSE", c: "2", ok: "12/12", reqs: "2.09", rtf: "23.0x", ttfaP50: "17", ttfaP95: "20", e2eP50: "780", e2eP95: "1545" },
  { backend: "vLLM SSE", c: "4", ok: "12/12", reqs: "3.46", rtf: "37.8x", ttfaP50: "19", ttfaP95: "23", e2eP50: "721", e2eP95: "1581" },
  { backend: "vLLM SSE", c: "8", ok: "16/16", reqs: "6.15", rtf: "64.2x", ttfaP50: "27", ttfaP95: "35", e2eP50: "791", e2eP95: "1839" },
  { backend: "VoxServe /v1/audio/speech", c: "1", ok: "12/12", reqs: "0.92", rtf: "9.4x", ttfaP50: "97", ttfaP95: "98", e2eP50: "948", e2eP95: "2102" },
  { backend: "VoxServe /v1/audio/speech", c: "2", ok: "12/12", reqs: "1.34", rtf: "14.5x", ttfaP50: "120", ttfaP95: "132", e2eP50: "1331", e2eP95: "2544" },
  { backend: "VoxServe /v1/audio/speech", c: "4", ok: "12/12", reqs: "2.40", rtf: "26.2x", ttfaP50: "128", ttfaP95: "142", e2eP50: "1241", e2eP95: "2484" },
  { backend: "VoxServe /generate", c: "1", ok: "12/12", reqs: "0.84", rtf: "10.0x", ttfaP50: "87", ttfaP95: "95", e2eP50: "1055", e2eP95: "2098" },
  { backend: "VoxServe /generate", c: "2", ok: "12/12", reqs: "1.40", rtf: "14.8x", ttfaP50: "115", ttfaP95: "120", e2eP50: "1140", e2eP95: "2412" },
  { backend: "VoxServe /generate", c: "4", ok: "12/12", reqs: "2.40", rtf: "26.2x", ttfaP50: "125", ttfaP95: "139", e2eP50: "1251", e2eP95: "2485" },
  { backend: "VoxServe urgent lane", c: "1", ok: "12/12", reqs: "1.01", rtf: "10.6x", ttfaP50: "81", ttfaP95: "82", e2eP50: "857", e2eP95: "1819" },
  { backend: "VoxServe urgent lane", c: "2", ok: "12/12", reqs: "1.34", rtf: "15.8x", ttfaP50: "102", ttfaP95: "106", e2eP50: "1201", e2eP95: "2526" },
  { backend: "VoxServe urgent lane", c: "4", ok: "12/12", reqs: "2.40", rtf: "26.3x", ttfaP50: "108", ttfaP95: "128", e2eP50: "1236", e2eP95: "2569" },
  { backend: "VoxServe urgent lane", c: "8", ok: "16/16", reqs: "4.39", rtf: "47.0x", ttfaP50: "121", ttfaP95: "174", e2eP50: "1285", e2eP95: "2697" },
];

export const rows001gateway = [
  { backend: "Buffered (previous behaviour)", c: "1", ok: "12/12", reqs: "1.11", rtf: "12.2x", ttfaP50: "794", ttfaP95: "1563", e2eP50: "794", e2eP95: "1564" },
  { backend: "Buffered (previous behaviour)", c: "4", ok: "12/12", reqs: "3.15", rtf: "33.4x", ttfaP50: "834", ttfaP95: "1720", e2eP50: "835", e2eP95: "1721" },
  { backend: 'SSE passthrough ("stream": true)', c: "1", ok: "12/12", reqs: "1.09", rtf: "12.3x", ttfaP50: "18", ttfaP95: "21", e2eP50: "792", e2eP95: "1720" },
  { backend: 'SSE passthrough ("stream": true)', c: "4", ok: "12/12", reqs: "3.23", rtf: "36.8x", ttfaP50: "22", ttfaP95: "26", e2eP50: "939", e2eP95: "1775" },
];

export const cols002 = [
  { key: "backend", label: "Backend" },
  { key: "c", label: "Concurrency", numeric: true },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "latP50", label: "Latency p50", numeric: true },
  { key: "latP95", label: "Latency p95", numeric: true },
  { key: "wer", label: "Overall WER" },
  { key: "en", label: "en" },
  { key: "de", label: "de" },
  { key: "el", label: "el" },
];

export const rows002 = [
  { backend: "vLLM Cohere 2.0", c: "1", ok: "42/42", reqs: "8.88", rtf: "103x", latP50: "77 ms", latP95: "173 ms", wer: "3.33%", en: "4.70%", de: "1.91%", el: "3.56%" },
  { backend: "vLLM Cohere 2.0", c: "4", ok: "42/42", reqs: "17.14", rtf: "200x", latP50: "173 ms", latP95: "354 ms", wer: "3.33%", en: "4.70%", de: "1.91%", el: "3.56%" },
  { backend: "CrispASR Q8_0 CPU", c: "1", ok: "42/42", reqs: "0.66", rtf: "7.7x", latP50: "1121 ms", latP95: "3794 ms", wer: "3.33%", en: "4.70%", de: "1.91%", el: "3.56%" },
  { backend: "Voxtral realtime (stack path)", c: "1", ok: "42/42", reqs: "0.40", rtf: "4.6x", latP50: "1993 ms", latP95: "6465 ms", wer: "39.04%", en: "14.73%", de: "2.46%", el: "101.78%" },
];

export const cols003 = [
  { key: "runtime", label: "Runtime" },
  { key: "c", label: "Concurrency", numeric: true },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "ttfaP50", label: "TTFA p50", numeric: true },
  { key: "ttfaP95", label: "TTFA p95", numeric: true },
  { key: "e2eP50", label: "E2E p50", numeric: true },
];

export const rows003 = [
  { runtime: "CUDA, serialized (lock)", c: "1", ok: "9/9", reqs: "1.26", rtf: "12.5x", ttfaP50: "744 ms", ttfaP95: "1378 ms", e2eP50: "747 ms" },
  { runtime: "CUDA, serialized (lock)", c: "2", ok: "9/9", reqs: "1.25", rtf: "12.5x", ttfaP50: "1644 ms", ttfaP95: "2116 ms", e2eP50: "1645 ms" },
  { runtime: "CUDA, serialized (lock)", c: "4", ok: "9/9", reqs: "1.27", rtf: "12.6x", ttfaP50: "2635 ms", ttfaP95: "3530 ms", e2eP50: "2637 ms" },
  { runtime: "ONNX CPU (16 threads)", c: "1", ok: "9/9", reqs: "0.12", rtf: "1.1x", ttfaP50: "7279 ms", ttfaP95: "16337 ms", e2eP50: "7281 ms" },
  { runtime: "ONNX CPU (16 threads)", c: "2", ok: "9/9", reqs: "0.15", rtf: "1.5x", ttfaP50: "10787 ms", ttfaP95: "23461 ms", e2eP50: "10791 ms" },
  { runtime: "ONNX CPU (16 threads)", c: "4", ok: "9/9", reqs: "0.20", rtf: "1.9x", ttfaP50: "15373 ms", ttfaP95: "34034 ms", e2eP50: "15377 ms" },
];

export const cols004 = [
  { key: "runtime", label: "Runtime" },
  { key: "c", label: "Concurrency" },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "latP50", label: "Latency p50", numeric: true },
  { key: "latP95", label: "Latency p95", numeric: true },
  { key: "en", label: "en WER" },
  { key: "de", label: "de WER" },
  { key: "ja", label: "ja CER" },
];

export const rows004 = [
  { runtime: "CUDA fp16", c: "1,4", ok: "84/84", reqs: "9.6", rtf: "131x", latP50: "162 ms", latP95: "357 ms", en: "6.90%", de: "2.73%", ja: "4.52%" },
  { runtime: "CPU fp32", c: "1,4", ok: "84/84", reqs: "2.9", rtf: "40x", latP50: "653 ms", latP95: "1390 ms", en: "6.90%", de: "2.73%", ja: "4.52%" },
];

export const cols005 = [
  { key: "model", label: "Model + runtime" },
  { key: "c", label: "Concurrency" },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "latP50", label: "Latency p50", numeric: true },
  { key: "latP95", label: "Latency p95", numeric: true },
  { key: "en", label: "en WER" },
  { key: "de", label: "de WER" },
  { key: "ja", label: "ja CER" },
];

export const rows005 = [
  { model: "0.6B Transformers CUDA", c: "1,4", ok: "84/84", reqs: "1.86", rtf: "25x", latP50: "1006 ms", latP95: "4642 ms", en: "8.78%", de: "4.64%", ja: "6.50%" },
  { model: "0.6B vLLM-Omni GPU", c: "1,4", ok: "84/84", reqs: "8.42", rtf: "114x", latP50: "146 ms", latP95: "379 ms", en: "7.84%", de: "4.64%", ja: "8.24%" },
  { model: "1.7B Transformers CUDA", c: "1,4", ok: "84/84", reqs: "1.85", rtf: "25x", latP50: "1128 ms", latP95: "4558 ms", en: "6.58%", de: "1.64%", ja: "2.90%" },
  { model: "0.6B Transformers CPU (c1)", c: "1", ok: "42/42", reqs: "0.41", rtf: "5.6x", latP50: "1775 ms", latP95: "6071 ms", en: "8.78%", de: "3.83%", ja: "6.73%" },
];

export const cols006 = [
  { key: "runtime", label: "Runtime" },
  { key: "c", label: "Concurrency", numeric: true },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "ttfaP50", label: "TTFA p50", numeric: true },
  { key: "ttfaP95", label: "TTFA p95", numeric: true },
  { key: "e2eP50", label: "E2E p50", numeric: true },
];

export const rows006 = [
  { runtime: "CPU (24 threads)", c: "1", ok: "9/9", reqs: "0.77", rtf: "5.8x", ttfaP50: "81 ms", ttfaP95: "91 ms", e2eP50: "1127 ms" },
  { runtime: "CPU (24 threads)", c: "2", ok: "9/9", reqs: "0.77", rtf: "5.8x", ttfaP50: "1165 ms", ttfaP95: "2421 ms", e2eP50: "2699 ms" },
  { runtime: "CPU (24 threads)", c: "4", ok: "9/9", reqs: "0.77", rtf: "5.8x", ttfaP50: "3913 ms", ttfaP95: "4783 ms", e2eP50: "5031 ms" },
  { runtime: "CPU voice-clone (1 clip)", c: "1", ok: "1/1", reqs: "2.41", rtf: "5.6x", ttfaP50: "56 ms", ttfaP95: "56 ms", e2eP50: "415 ms" },
  { runtime: "GPU (spot-check, 3 clips)", c: "1", ok: "3/3", reqs: "2.41", rtf: "18.6x", ttfaP50: "19 ms", ttfaP95: "19 ms", e2eP50: "365 ms" },
];

export const cols007 = [
  { key: "chunk", label: "Chunk" },
  { key: "c", label: "Concurrency" },
  { key: "ok", label: "OK" },
  { key: "reqs", label: "req/s", numeric: true },
  { key: "rtf", label: "RTF", numeric: true },
  { key: "e2eP50", label: "E2E p50", numeric: true },
  { key: "e2eP95", label: "E2E p95", numeric: true },
  { key: "fpP50", label: "First-partial p50", numeric: true },
  { key: "fpP95", label: "First-partial p95", numeric: true },
  { key: "wer", label: "en WER" },
];

export const rows007 = [
  { chunk: "160 ms", c: "1,4", ok: "28/28", reqs: "0.80", rtf: "8.1x", e2eP50: "2145 ms", e2eP95: "5326 ms", fpP50: "21 ms", fpP95: "35 ms", wer: "7.52%" },
  { chunk: "560 ms", c: "1,4", ok: "28/28", reqs: "2.07", rtf: "21.0x", e2eP50: "748 ms", e2eP95: "2286 ms", fpP50: "24 ms", fpP95: "36 ms", wer: "9.09%" },
  { chunk: "1120 ms", c: "1,4", ok: "28/28", reqs: "4.20", rtf: "42.6x", e2eP50: "354 ms", e2eP95: "1110 ms", fpP50: "19 ms", fpP95: "26 ms", wer: "8.46%" },
  { chunk: "CPU 560 ms", c: "1,4", ok: "28/28", reqs: "0.35", rtf: "6.7x", e2eP50: "2381 ms", e2eP95: "7407 ms", fpP50: "75 ms", fpP95: "79 ms", wer: "9.09%" },
];
