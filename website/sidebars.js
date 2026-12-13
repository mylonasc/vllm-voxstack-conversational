/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  docs: [
    "intro",
    "architecture",
    "setup",
    "factory",
    "operations",
    "cli",
    "http-api",
    {
      type: "category",
      label: "Engines",
      link: { type: "doc", id: "engines/index" },
      items: [
        "engines/voxtral",
        "engines/qwen3-tts",
        "engines/cohere-transcribe",
        "engines/granite-turboctc",
        "engines/qwen3-asr",
        "engines/nemotron-streaming",
        "engines/faster-whisper",
        "engines/libra-tts",
        "engines/pocket-tts",
      ],
    },
    "agent",
    "troubleshooting",
    {
      type: "category",
      label: "Spikes",
      link: { type: "doc", id: "spikes/index" },
      items: [
        "spikes/voices",
        "spikes/voxserve-tts",
        "spikes/cohere-transcribe-stt",
        "spikes/libra-tts",
        "spikes/granite-stt",
        "spikes/qwen3-asr",
        "spikes/pocket-tts",
        "spikes/nemotron-stt",
      ],
    },
  ],
};

export default sidebars;
