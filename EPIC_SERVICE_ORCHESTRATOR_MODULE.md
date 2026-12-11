# EPIC: Service Orchestrator + Factory Module

**Status:** complete (S01–S09 merged into `service-orch-dev`; 111 factory tests + 324 total green, 3 skipped) · **Branch:** `service-orch-dev` · **Scope:** local deployment first
**Replaces / extends:** `supervisor/` as single-engine actuator, `admin/catalog.py` as model list,
`engines/ports.py` + `app/config.py:ENGINE_PORT_DEFAULTS` as port truth, gateway `/engines/*` proxy as front door.
**Defers:** remote fleet, manifest-generated compose, full `admin/` replacement, flexible LLM providers.

## 1. Problem

* `deploy/compose.yaml` starts only `vllm / vllm-tts / api / admin / agent`. The 7 custom engines
  (`engines/*/Dockerfile` + `server.py` + `capability.json`) have canonical ports in
  `engines/ports.py:19` and a gateway proxy in `app/main.py:331`, but **nothing can start/stop them**.
* `supervisor/supervisor.py:377` owns exactly one `vllm serve` child (`voxtral` | `qwen3-tts`,
  `infer_family` + `build_command`). No multi-slot (`stt/tts`), no VRAM arbitration, no harness support,
  no capability-aware selection.
* `admin/catalog.py:16` is a hand list; `CapabilityRecord` (`app/adapters/base.py:222`),
  `engines/*/capability.json`, and `BackendInfo` (`app/adapters/registry.py`) disagree by construction.
* Device policy (`engines/README.md:17`: resident `0.60/0.18` vLLM pair on 24 GB; exclusive on-demand GPU;
  CPU-first coexist) is docs-only.

## 2. Goals

1. `factory/` = single source of truth: `list(role) / get(id) / active() / select() / validate() / plan() / apply()`.
2. Custom backends are **startable**: `factory services start <family> --device cpu|cuda`, health-gated on harness
   `GET /health` + warm-gated `GET /ready`, addressable via existing gateway `/engines/*` proxy with no gateway change.
3. Combinations: `Selection = {stt, tts, llm}` where `llm` stays `OPENAI_MODEL` string passthrough (typed stub for future providers).
4. Reuse: `supervisor.LoadOptions/build_command`, `registry.match_capabilities`, `harness.EngineHarness` contract,
   `ports.py` as port truth, `capability.json` + `CapabilityRecord` merged.
5. `factory/` eventually replaces the backend part of `admin/api/models/*`; `admin` metrics/logs UI stays.

Non-goals: container build system, nightly certification changes, gateway routing rewrite, LLM tool-calling, RTVI.

## 3. Architecture

```text
factory/
  __init__.py       # list_models / get / active / select / validate / plan / apply
  spec.py           # ModelSpec, RuntimeSpec, Slot, ServiceSpec (frozen dataclasses)
  catalog.py        # static registry; migrates admin/catalog.py; validates against capability.json
  compat.py         # capability merge: CapabilityRecord + capability.json + BackendInfo
  runtimes.py       # RuntimeDriver protocol: vllm.py, vllm_omni.py, custom.py, external.py
  controller.py     # Selection -> Plan -> Apply; fans out to backends
  services/
    descriptor.py   # ServiceSpec from ModelSpec (image, ports, env, volumes, gpu_class)
    manager.py      # ServiceManager protocol: list/status/start/stop/logs/wait_ready
    docker.py       # Phase-1 impl: stdlib subprocess docker run/rm (mirrors supervisor style)
    process.py      # CPU dev without docker: python server.py --port ...
    gpu.py          # GPU arbiter: resident / exclusive-gpu / cpu classes + lock
    state.py        # desired/actual state.json (mirrors ADMIN_STATE_FILE pattern)
  cli.py            # python -m factory {list,select,services start|stop|status|logs,plan,apply}
```

* **ModelSpec** (`spec.py`): `id (HF id, PK), role: stt|tts|llm, runtime: vllm|vllm-omni|custom-harness|cpu-local|external-api,`
  `family, params, size_gb, license, languages, voices, streaming, capabilities: CapabilityRecord,`
  `serving: {image, port(host/container from ports.py), device, concurrency, env_defaults}`.
* **RuntimeDriver** (`runtimes.py`): `validate(spec) / build_command(spec, overrides) / probe(url) / warm()`.
  `VllmDriver/VllmOmniDriver` are thin wrappers importing `supervisor.infer_family/build_command/LoadOptions` —
  no fork. `CustomDriver` = fixed image, no `/load`. `ExternalDriver` = no-op (LLM).
* **Controller** (`controller.py`): pure `plan(selection) -> list[Action]` (`StopService | StartService | SupervisorLoad | WaitReady`),
  then `apply(plan, dry_run)`. Order enforced: stop conflicting exclusive-GPU first, then load resident, then start on-demand.
* **ServiceManager** (`services/manager.py`): container lifecycle only. Model lifecycle inside vLLM stays in supervisor.
  Compose keeps owning containers in Phase 1; `docker.py` uses `docker run --rm --name voxstack-<family>
  -p <host>:<container> -v hf-cache:/cache -e DEVICE=... <image>` + poll `/ready` (honor `Retry-After: 15`,
  timeout 5 min). `ENGINE_API_KEY` passed through; gateway never forwards client creds (`app/main.py:376` stays).

## 4. Acceptance criteria

* AC1 — `python -m factory list --role stt` lists ≥7 STT + ≥4 TTS entries with `params/license/size/capabilities`; ports match
  `engines/ports.py`, gateway mirror test still passes (`tests/test_ports_registry.py` green + new `tests/test_factory_*.py`).
* AC2 — `factory services start faster-whisper --device cpu && curl localhost:8019/ready` → `200 {"status":"ready"}`;
  `gateway GET /engines/faster-whisper/v1/models` proxies 200 with v0.2 record. `stop` frees the port; `status` reflects it.
* AC3 — `select(tts=pocket-tts)` + `plan()` refuses to co-start `nemotron-streaming:cuda` while both vLLMs resident with typed
  `engine_overloaded` + actionable hint (`unload`/`--device cpu`); CPU pair co-starts fine.
* AC4 — vLLM path unchanged: `plan(selection{stt=voxtral-realtime})` emits single `SupervisorLoad(vllm:8001)` payload byte-identical
  to current `supervisor.build_command` output; `apply --dry-run` prints it, changes nothing.
* AC5 — `factory.active()` merges `vllm:8001/status`, `vllm-tts:8001/status`, harness `/v1/models`, agent settings into one
  `Selection`; never raises when engines down (degrades to configured defaults, like `agent/capabilities.py:20`).
* AC6 — No regression: `pytest`, `ruff`, `compileall` green; base `compose.yaml` services untouched; gateway proxy behavior unchanged.

## 5. Implementation slices

| ID | Slice | Depends | Deliverable | Test | Status |
|----|-------|---------|-------------|------|--------|
| S01 | `spec.py` + `catalog.py` skeleton | — | `ModelSpec/ServiceSpec` dataclasses; catalog migrated from `admin/catalog.py` + all `capability.json`; `list/get` read-only | `tests/test_factory_catalog.py`: count/fields/ports match registry | ✅ done (`1d8a66d`, 4 tests) |
| S02 | `compat.py` capability merge | S01 | `merge(adapter_caps, capability.json)` → single `CapabilityRecord.to_dict()`; voice/language validation helpers reused by gateway/agent | unit: unknown voice → `invalid_voice` before engine call | ✅ done (`805e770`, 15 tests) |
| S03 | `runtimes.py` vLLM drivers | S01 | `VllmDriver/VllmOmniDriver` delegating to `supervisor.build_command/LoadOptions`; `plan --dry-run` for resident pair | golden: command == current supervisor output for voxtral + qwen3-tts | ✅ done (`95c90e3`, 6 tests) |
| S04 | `services/descriptor.py` + `manager.py` + `state.py` | S01 | `ServiceSpec` per `ENGINE_FAMILIES`; `ServiceManager` protocol; `active.json` read/write | unit: descriptor ports/env per Dockerfile, no docker needed | ✅ done (`6849aae`, 5 tests; 30 total with S01–S03) |
| S05 | `services/docker.py` start/stop/wait_ready | S04 | `subprocess docker run/rm/logs`, `/health→/ready` poll, `status()`; `cli services start/stop/logs/status` for CPU-first families only | integration (marked, docker-gated): faster-whisper + pocket-tts lifecycle | ✅ done (`56a9865`, 16 tests +1 skipped docker-gated) |
| S06 | `services/gpu.py` arbiter | S04 | `resident/exclusive-gpu/cpu` classes from `engines/README.md`; lock + `engine_overloaded` typed error with hint | unit: resident+exclusive conflict matrix; sequential acquire | ✅ done (`5836859`, 14 tests) |
| S07 | `controller.py` plan/apply | S03,S05,S06 | `Selection{stt,tts,llm stub}`; `validate()` (role + `match_capabilities` + VRAM + device); ordered `Action` list; `SupervisorBackend` + `HarnessBackend` | unit: plan ordering (stop→load→start); dry-run golden | ✅ done (`99866f6`, 12 tests; 77 total) |
| S08 | `cli.py` + `__init__.py` public API | S07 | `python -m factory list/select/plan/apply/services ...`; `factory.active()` merged status | e2e dry-run: full combination without docker; docs update | ✅ done (`be530aa`, 18 tests; 95 factory total, 308 repo total) |
| S09 (follow-up) | compose override gen + admin backend swap | S08 | `factory up --stt X --tts Y` writes `compose.factory.yaml`; `admin/api/models/*` proxies to factory | nightly-gated; not in Phase 1 | ✅ done (`5bd88c5`; `factory/compose.py` + `admin_bridge.py` + `POST /api/models/plan` dry-run + `Dockerfile.admin COPY factory`; 16 tests; 111 factory / 324 repo total) |

Order: S01 → S02 → S03 ∥ S04 → S05 → S06 → S07 → S08. S03/S04 parallelizable. S05 docker tests excluded from default CI (`-m "not docker"`), run nightly.

## 6. Risks

* Docker-in-CI flake → gate S05 behind marker + nightly only; default suite stays fake-based.
* VRAM overcommit on 24 GB → `gpu.py` conservative default (deny exclusive when resident pair ready); `--force` explicit + logged.
* State drift (supervisor `state.json` vs `factory/active.json`) → factory reads supervisor `/status` as truth, writes only its own file; gateway precedence unchanged.
* Scope creep into LLM flexibility → `llm` is `ExternalDriver` stub with `model: str`; provider interface lands after S08.

## 7. References

* Contracts: `docs/EPIC_INTERFACE_UNIFICATION.md:§4.4–§4.6`, `docs/notes/deferred-interfaces.md`
* Reuse: `supervisor/supervisor.py:108,302,329`, `app/adapters/registry.py:29,39,98`, `app/adapters/base.py:222`,
  `engines/harness/harness.py:172`, `engines/ports.py:19`, `app/config.py:22`, `app/main.py:331`, `agent/capabilities.py:20`
