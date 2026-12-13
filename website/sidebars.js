/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  docs: [
    "intro",
    "architecture",
    "setup",
    "factory",
    "operations",
    "agent",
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
