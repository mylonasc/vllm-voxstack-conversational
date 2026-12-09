import React from "react";
import Link from "@docusaurus/Link";
import useDocusaurusContext from "@docusaurus/useDocusaurusContext";
import Layout from "@theme/Layout";
import styles from "./index.module.css";

const cards = [
  {
    title: "Voice agent pipeline",
    text: "Microphone → gateway STT → LLM → gateway TTS → speaker. Each stage is swappable: switch engines live from the admin dashboard.",
    to: "/spikes/voices",
  },
  {
    title: "Self-hosted engines",
    text: "Voxtral STT and Qwen3-TTS behind one gateway on a single GPU, with an admin control plane for loading models and reading metrics.",
    to: "/intro",
  },
  {
    title: "Benchmark spikes",
    text: "Time-boxed model comparisons with harnesses, raw JSON and listening samples — Libra, Granite, Qwen3-ASR, Pocket TTS, Nemotron and more.",
    to: "/spikes",
  },
];

function Card({ title, text, to }) {
  return (
    <div className={styles.card}>
      <h3>{title}</h3>
      <p>{text}</p>
      <Link className="button button--primary" to={to}>
        Open
      </Link>
    </div>
  );
}

export default function Home() {
  const { siteConfig } = useDocusaurusContext();
  return (
    <Layout
      title="Local multi-model speech stack"
      description={siteConfig.tagline}
    >
      <header className={styles.hero}>
        <div className={styles.heroInner}>
          <p className={styles.kicker}>
            Actively developed · experiments in self-hosting TTS/STT + agent
            backends
          </p>
          <h1>VoxStack</h1>
          <p className={styles.tagline}>
            A local multi-model speech stack for speech-enabled agents:
            realtime transcription and synthesis served by vLLM on your own
            GPU, with a Pipecat voice agent on top — plus a running series
            of benchmark spikes comparing alternative open models.
          </p>
          <div className={styles.buttons}>
            <Link className="button button--primary button--lg" to="/intro">
              Get started
            </Link>
            <Link
              className="button button--secondary button--lg"
              to="/spikes/voices"
            >
              ▶ Listen to the voices
            </Link>
          </div>
        </div>
      </header>
      <main className={styles.cards}>
        {cards.map((c) => (
          <Card key={c.title} {...c} />
        ))}
      </main>
    </Layout>
  );
}
