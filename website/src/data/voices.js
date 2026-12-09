// Fixed multilingual TTS phrase set + per-variant wav artifacts.
// Audio lives under website/static/audio/<variant>/ and is copied verbatim
// from spikes/*/results/voices/ — the files committed in the repo.

export const phrases = [
  {
    id: "greeting",
    en: "Good evening! Your table for two is ready.",
    de: "Guten Abend! Ihr Tisch für zwei ist bereit.",
  },
  {
    id: "price",
    en: "The total is $42.50, due at half past six.",
    de: "Der Gesamtbetrag ist 42,50 Euro, fällig um halb sieben.",
  },
  {
    id: "nameday",
    en: "Doctor Müller will see you on Friday, March 14th.",
    de: "Frau Doktor Müller empfängt Sie am Freitag, dem 14. März.",
  },
  {
    id: "request",
    en: "Excuse me, could you speak a little more slowly, please?",
    de: "Entschuldigen Sie, könnten Sie bitte etwas langsamer sprechen?",
  },
];

// Variants with committed samples. enDir/deDir hold {clipId: seconds}.
export const variants = [
  {
    id: "qwen-vllm",
    label: "Qwen3-TTS 0.6B via vLLM (ryan)",
    spike: "001",
    dir: "audio/001/qwen-vllm",
    en: { greeting: 4.8, price: 6.1, nameday: 14.2, request: 6.6 },
    de: { greeting: 3.6, price: 5.5, nameday: 4.8, request: 3.8 },
  },
  {
    id: "libra-cuda",
    label: "Libra-TTS CUDA (nina)",
    spike: "003",
    dir: "audio/003/libra-cuda",
    en: { greeting: 3.2, price: 5.6, nameday: 3.9, request: 3.8 },
    de: { greeting: 3.5, price: 6.0, nameday: 5.1, request: 4.2 },
  },
  {
    id: "libra-onnx",
    label: "Libra-TTS ONNX CPU (nina)",
    spike: "003",
    dir: "audio/003/libra-onnx",
    en: { greeting: 3.1, price: 5.1, nameday: 3.8, request: 3.6 },
    de: { greeting: 3.3, price: 5.8, nameday: 5.1, request: 3.8 },
  },
  {
    id: "pocket-en-cpu",
    label: "Pocket TTS english CPU (alba)",
    spike: "006",
    dir: "audio/006/pocket-en-cpu",
    en: { greeting: 2.6, price: 3.9, nameday: 2.6, request: 3.0 },
    de: null,
  },
  {
    id: "pocket-de-cpu",
    label: "Pocket TTS german CPU (alba)",
    spike: "006",
    dir: "audio/006/pocket-de-cpu",
    en: null,
    de: { greeting: 3.2, price: 6.2, nameday: 3.6, request: 3.2 },
  },
];

export function clipUrl(variantDir, lang, clipId) {
  return `${variantDir}/${lang}-${clipId}.wav`;
}
