# Contract: Capability record v0.2.0

`GET /v1/models` entries carry a versioned, deployment-specific profile.
Four provenance levels stay distinct: model (weights), runtime (server
image), deployment (enabled here), verified (conformance observed).

## Fields

| Field | Semantics |
| - | - |
| `id` | Engine id, `org/model` form. |
| `version` | Record version, currently `0.2`. |
| `tasks` | Subset of `transcribe-batch`, `transcribe-streaming`, `synthesize`, `multimodal-chat`, `speech-transform`. |
| `input_streaming` | `complete` (whole clip/text), `segmented` (chunked append+commit), or `incremental` (open-ended append/flush). |
| `output_streaming` | `buffered` (one body), `delivery-chunked` (framing over batch synthesis), or `generation-streaming` (native incremental output). |
| `partials` | `native` (append-only deltas), `revised` (replace-by-id deltas), or `none`. |
| `turn_ownership` | `external` (gateway endpoints), `model` (engine owns turns), or `continuous` (no turns). |
| `overlap` | Whether concurrent input and output is supported. |
| `timestamps` | `none`, `word`, or `segment`. |
| `languages` | Declared BCP-47 coverage; unsupported tags are rejected before dispatch. |
| `voices` | Declared TTS catalog; unknown names are rejected before dispatch. |
| `voice_cloning` | Whether `POST /v1/voices` upload is enabled. |
| `voice_ref_kinds` | Subset of `name`, `clone`, `audio`, `audio+transcript`, `cached`, `text`, `intrinsic`. |
| `concurrency` | `shared-server` or `single-lane` (lock + bounded queue + replicas). |
| `queue_depth` | Bounded queue size for single-lane engines; overload yields 429. |
| `session_affinity` | Whether turns must stick to one replica. |
| `transports` | Subset of `http`, `sse`, `websocket`, `grpc`, `in-process`. |
| `license` | SPDX id or declared license string; gating is surfaced before download. |
| `extras` | Accepted engine-specific request fields; undeclared fields yield `422 unsupported_capability`. |
| `provenance` | `{model, runtime, deployment, verified}` revisions. |

## Example

```json
{
  "id": "org/model",
  "version": "0.2",
  "tasks": ["transcribe-streaming"],
  "input_streaming": "segmented",
  "output_streaming": "generation-streaming",
  "partials": "revised",
  "turn_ownership": "external",
  "overlap": false,
  "timestamps": "segment",
  "languages": ["en", "de"],
  "voices": [],
  "voice_cloning": false,
  "voice_ref_kinds": ["name"],
  "concurrency": "single-lane",
  "queue_depth": 4,
  "session_affinity": true,
  "transports": ["websocket"],
  "license": "apache-2.0",
  "extras": ["chunk_ms"],
  "provenance": {"model": "m-1.0", "runtime": "img:7", "deployment": "d-3", "verified": "eifn-09/2026-12-10"}
}
```

No model is normative in this spec; the examples above are illustrative only
(a batch STT server for `transcribe-batch`, a token-streaming TTS server for
`generation-streaming`). `schemas/capability-record.schema.json` is normative
for shape; this document is normative for meaning.
