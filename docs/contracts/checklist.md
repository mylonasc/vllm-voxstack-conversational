# Conformance checklist — contract v0.2.0 (EIFN-01)

One row per clause. Each row is asserted as *declared* (record says it) and
*observed* (harness measured it) in `EIFN-03`; a mismatch fails conformance.

## Voices and languages

- [ ] Unknown voice is rejected with `invalid_voice` before the engine runs.
- [ ] Cloned voice without cloning enabled (or undecodable sample) is 400.
- [ ] Unsupported language is rejected with `unsupported_language`; an engine
      that ignores `language` declares empty coverage instead of pretending.

## Capabilities and streaming

- [ ] `GET /v1/models` record validates against
      `schema/capability-record.schema.json`.
- [ ] `output_streaming: generation-streaming` shows TTFA far below E2E;
      `delivery-chunked` and `buffered` never claim native TTFA.
- [ ] `partials: none` emits no deltas; `revised` replaces by
      `(segment_id, revision)`; `native` without ids is a failure.
- [ ] `timestamps` omitted exactly where the record says `none`.
- [ ] Undeclared `extras` field → `422 unsupported_capability`.
- [ ] `concurrency: single-lane` serializes N parallel requests (lock +
      bounded queue); overload → `429 engine_overloaded` with depth.

## Realtime and interruption

- [ ] Each cancel op behaves per `realtime.md` or is declared unsupported.
- [ ] Cancel is acknowledged; stale audio after cancel is measured, not assumed.
- [ ] Model-owned (`native-duplex`) turns run without gateway VAD commits.
- [ ] Backpressure surfaces as 429, never as silent drops; sessions clean up.

## Errors and lifecycle

- [ ] Each error code maps to its HTTP status and `retryable` per `errors.md`.
- [ ] `engine_loading` carries `Retry-After`; `engine_overloaded` carries depth.
- [ ] `/ready` is gated on `warm()`; cold first-use pays no hidden JIT cost.
- [ ] Adapter overhead is inside budget (p50 < 20 ms, p99 < 75 ms over direct).

## P0 validation probes (block freeze)

- [ ] Incremental TTS: native streaming vs gateway splitting distinguished;
      cancel and session reuse exercised.
- [ ] Voice conditioning: preset, reference audio, cached, `clone:<id>` paths.
- [ ] Audio-native reasoning contract shape is reserved and reviewed.
- [ ] Duplex: overlap, silence handling, model-owned turns, context after cancel.
- [ ] Rich ASR: segments, revisions, perception observations where declared.
