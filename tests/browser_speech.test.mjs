import assert from "node:assert/strict";
import test from "node:test";
import { resetSpeechFields, speechChoices, speechDecoder } from "../examples/browser/speech.mjs";

test("only ready engines with compatible tasks are selectable", () => {
  const stt = (id, runtime, tasks, status = "ready") => ({
    id, model: id, runtime, status, role: "stt", capabilities: { tasks },
  });
  const choices = speechChoices({ data: [
    stt("resident", "vllm", ["transcribe-batch", "transcribe-streaming"]),
    stt("loading", "vllm", ["transcribe-streaming"], "loading"),
    stt("wrong-model", "custom-harness", ["transcribe-batch"], "model_mismatch"),
    stt("batch", "custom-harness", ["transcribe-batch"]),
    stt("wrong-protocol", "custom-harness", ["transcribe-streaming"]),
  ] }, "stt");
  assert.deepEqual(choices.map(({ id, batch, realtime }) => [id, batch, realtime]), [
    ["resident", true, true], ["batch", true, false],
  ]);
});

test("switching TTS engine resets all binding-dependent fields", () => {
  const tts = (id, model, runtime, languages, voices, language, output_streaming) => ({
    id, model, runtime, role: "tts", status: "ready", default_language: language,
    capabilities: { tasks: ["synthesize"], languages, voices, output_streaming },
  });
  const [resident, custom] = speechChoices({ data: [
    tts("qwen3-tts", "qwen", "vllm-omni", ["English", "French"], ["ryan", "vivian"], "English", "buffered"),
    tts("libra-tts", "libra", "custom-harness", [], ["aliya", "nina"], "en", "delivery-chunked"),
  ] }, "tts");
  globalThis.Option = function (label, value) { Object.assign(this, { label, value }); };
  const field = () => ({ value: "", replaceChildren(...items) { this.options = items; } });
  const fields = { model: field(), language: field(), voice: field() };
  resetSpeechFields(resident, fields);
  assert.equal(resident.streaming, false);
  fields.language.value = "French";
  fields.voice.value = "vivian";
  resetSpeechFields(custom, fields);
  assert.equal(custom.streaming, true);
  assert.equal(custom.framing, "pcm");
  assert.deepEqual([fields.model.value, fields.language.value, fields.voice.value], ["libra", "en", "aliya"]);
  assert.deepEqual(fields.voice.options.map((option) => option.value), ["aliya", "nina"]);
  resetSpeechFields(undefined, fields);
  assert.deepEqual([fields.model.value, fields.language.value, fields.voice.value], ["", "", ""]);
});

test("harness raw PCM starts playing without a RIFF header", () => {
  const decode = speechDecoder("pcm");
  const audio = decode({ audio: "AAEC", sample_rate: 22050 });
  assert.equal(audio.sampleRate, 22050);
  assert.equal(audio.channels, 1);
  assert.deepEqual([...audio.bytes], [0, 1]);
  assert.deepEqual([...decode({ audio: "Aw==" }).bytes], [2, 3]);
});

test("resident WAV SSE works with split header and PCM samples", () => {
  const bytes = Buffer.from("524946462800000057415645666d74201000000001000100c05d000080bb000002001000646174610400000001020304", "hex");
  const decode = speechDecoder("wav");
  const event = (start, end) => ({ audio: bytes.subarray(start, end).toString("base64") });
  assert.equal(decode(event(0, 10)), null);
  assert.equal(decode(event(10, 45)), null);
  const audio = decode(event(45));
  assert.equal(audio.sampleRate, 24000);
  assert.equal(audio.channels, 1);
  assert.deepEqual([...audio.bytes], [1, 2, 3, 4]);
});
