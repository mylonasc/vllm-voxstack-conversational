# Contract: Error taxonomy — v0.2.0

HTTP status + JSON envelope `{"message", "code", "retryable"}`. The `code`
is closed; `retryable` drives gateway retry without string-matching.

## Codes

| Code | HTTP | Retryable | Semantics |
| - | - | - | - |
| `invalid_voice` | 400 | no | Voice not in the declared catalog or unresolvable `VoiceRef`. |
| `unsupported_language` | 400 | no | Language outside declared coverage; rejected before dispatch. |
| `unsupported_capability` | 422 | no | Undeclared `extras` field, op, or profile for this engine. |
| `audio_too_long` | 413 | no | Clip exceeds the deployment's maximum duration. |
| `bad_audio` | 400 | no | Undecodable, empty, or wrong-format audio payload. |
| `engine_loading` | 503 | yes | Model warming; response carries `Retry-After`. |
| `engine_overloaded` | 429 | yes | Queue full; response carries current queue depth. |
| `upstream_timeout` | 504 | yes | Engine did not answer within the turn timeout. |
| `internal` | 500 | no | Anything else; never used for a classified case above. |

Every error is logged with model + status + code. Errors swallowed or
reworded at any hop are a conformance failure.
