// @ts-check

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: "VoxStack",
  tagline: "Local multi-model speech stack — realtime STT, TTS and voice agents",
  favicon: "img/favicon.svg",

  url: "https://mylonasc.github.io",
  baseUrl: "/vllm-voxstack-conversational/",

  organizationName: "mylonasc",
  projectName: "vllm-voxstack-conversational",
  deploymentBranch: "gh-pages",
  trailingSlash: false,

  onBrokenLinks: "throw",
  onBrokenMarkdownLinks: "warn",

  i18n: {
    defaultLocale: "en",
    locales: ["en"],
  },

  presets: [
    [
      "classic",
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          sidebarPath: "./sidebars.js",
          routeBasePath: "/",
        },
        blog: false,
        theme: {
          customCss: "./src/css/custom.css",
        },
      }),
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      colorMode: {
        defaultMode: "dark",
        respectPrefersColorScheme: false,
      },
      navbar: {
        title: "VoxStack",
        logo: { alt: "VoxStack", src: "img/logo.svg" },
        items: [
          { to: "/intro", label: "Docs", position: "left" },
          { to: "/spikes", label: "Spikes", position: "left" },
          { to: "/spikes/voices", label: "Voice samples", position: "left" },
          {
            href: "https://github.com/mylonasc/vllm-voxstack-conversational",
            label: "GitHub",
            position: "right",
          },
        ],
      },
      footer: {
        style: "dark",
        links: [
          {
            title: "Stack",
            items: [
              { label: "Getting started", to: "/intro" },
              { label: "Voice agent pipeline", to: "/spikes/voices" },
            ],
          },
          {
            title: "Benchmarks",
            items: [
              { label: "All spikes", to: "/spikes" },
              { label: "Code & results", href: "https://github.com/mylonasc/vllm-voxstack-conversational/tree/main/spikes" },
            ],
          },
        ],
        copyright: `VoxStack — actively developed speech-stack experiments.`,
      },
    }),
};

export default config;
