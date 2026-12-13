export function speechChoices(payload, role) {
  return (Array.isArray(payload?.data) ? payload.data : [])
    .filter((row) => row?.role === role && row.status === "ready" && row.id && row.model)
    .map((row) => {
      const caps = row.capabilities || {};
      const has = (task) => Array.isArray(caps.tasks) && caps.tasks.includes(task);
      return {
        id: row.id, model: row.model, default: row.default === true,
        batch: has("transcribe-batch"),
        realtime: row.runtime === "vllm" && has("transcribe-streaming"),
        synthesis: has("synthesize"),
        streaming: ["generation-streaming", "delivery-chunked"].includes(caps.output_streaming),
        framing: row.runtime === "custom-harness" ? "pcm" : "wav",
        voices: Array.isArray(caps.voices) ? caps.voices : [],
        languages: Array.isArray(caps.languages) ? caps.languages : [],
        language: row.default_language || "",
      };
    })
    .filter((choice) => role === "stt" ? choice.batch || choice.realtime : choice.synthesis);
}

export function enginePicker(select, role, onChange, onStatus) {
  let choices = [];
  let pending;
  function selected() {
    return choices.find((item) => item.id === select.value);
  }
  async function load(base, key) {
    pending?.abort();
    const request = new AbortController();
    pending = request;
    const previous = select.value;
    choices = [];
    select.replaceChildren();
    onChange();
    onStatus("Discovering engines…");
    const timer = setTimeout(() => request.abort(), 8000);
    try {
      const headers = key ? { Authorization: "Bearer " + key } : {};
      const response = await fetch(base + "/engines", { headers, signal: request.signal });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const payload = await response.json();
      if (pending !== request) return;
      choices = speechChoices(payload, role);
      for (const item of choices) select.add(new Option(`${item.id} — ${item.model}`, item.id));
      select.value = (choices.find((item) => item.id === previous) ||
        choices.find((item) => item.default) || choices[0])?.id || "";
      onChange();
      onStatus(choices.length ? "Idle" : `No ready ${role.toUpperCase()} engines. Refresh after startup.`);
    } catch (error) {
      if (pending === request) onStatus(`Engine discovery failed: ${error.message}`, "error");
    } finally {
      clearTimeout(timer);
    }
  }
  select.addEventListener("change", onChange);
  return { load, selected };
}

export function resetSpeechFields(choice, { model, language, voice }) {
  model.value = choice?.model || "";
  const languages = [...new Set([...(choice?.languages || []), choice?.language].filter(Boolean))];
  language.replaceChildren(new Option("Engine default", ""),
    ...languages.map((value) => new Option(value, value)));
  language.value = choice?.language || "";
  if (voice) {
    const voices = choice?.voices || [];
    voice.replaceChildren(...(voices.length ? voices.map((value) => new Option(value, value)) :
      [new Option("Engine default", "")]));
    voice.value = voices[0] || "";
  }
}

function join(a, b) {
  if (!a.length) return b;
  const result = new Uint8Array(a.length + b.length);
  result.set(a);
  result.set(b, a.length);
  return result;
}

function wavHeader(bytes) {
  if (bytes.length < 12) return null;
  const tag = (offset) => String.fromCharCode(...bytes.subarray(offset, offset + 4));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Expected WAV-framed audio");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let format;
  for (let pos = 12; pos + 8 <= bytes.length;) {
    const id = tag(pos);
    const size = view.getUint32(pos + 4, true);
    const offset = pos + 8;
    if (id === "data") {
      if (!format) throw new Error("Missing WAV format");
      return { ...format, offset };
    }
    if (id === "fmt " && size >= 16 && offset + 16 <= bytes.length) {
      const channels = view.getUint16(offset + 2, true);
      const sampleRate = view.getUint32(offset + 4, true);
      if (view.getUint16(offset, true) !== 1 || view.getUint16(offset + 14, true) !== 16) {
        throw new Error("Expected PCM16 audio");
      }
      format = { channels, sampleRate };
    }
    pos = offset + size + (size & 1);
  }
  if (bytes.length > 65536) throw new Error("Invalid WAV header");
  return null;
}

// Harness frames carry raw PCM with a sample rate. Resident SSE carries a
// WAV header followed by PCM, and either stream can split a sample in two.
export function speechDecoder(framing) {
  let remaining = new Uint8Array();
  let format;
  return (event) => {
    if (!event?.audio) return null;
    let bytes = join(remaining, Uint8Array.from(atob(event.audio), (char) => char.charCodeAt(0)));
    if (!format) {
      if (framing === "wav") {
        format = wavHeader(bytes);
        if (!format) {
          remaining = bytes;
          return null;
        }
        bytes = bytes.subarray(format.offset);
      } else {
        format = { sampleRate: event.sample_rate, channels: event.channels || 1 };
      }
      if (!Number.isInteger(format.sampleRate) || format.sampleRate <= 0 ||
          ![1, 2].includes(format.channels)) throw new Error("Invalid PCM stream format");
    }
    const frameSize = 2 * format.channels;
    const end = bytes.length - bytes.length % frameSize;
    remaining = bytes.subarray(end);
    return end ? { bytes: bytes.subarray(0, end), ...format } : null;
  };
}
