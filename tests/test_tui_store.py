"""Tests for the TUI store (fakes only: no docker, no curses, no network)."""

from __future__ import annotations

import json

from factory.tui.compose_client import StackService
from factory.tui.store import Store, gpu_summary


class FakeManager:
    """ServiceManager-shaped fake with scripted statuses."""

    def __init__(self, statuses=None):
        self.statuses = dict(statuses or {})
        self.calls: list[tuple] = []
        self.fail_start: set[str] = set()

    def list_services(self):
        return [{"family": fam, "running": st.get("running", False),
                 "health": st.get("health", "unknown")}
                for fam, st in self.statuses.items()]

    def status(self, family):
        return {"family": family, **self.statuses.get(family, {"running": False})}

    def start(self, family, device="auto", model_id=None):
        self.calls.append(("start", family, device, model_id))
        if family in self.fail_start:
            return {"started": False, "running": False, "error": "boom"}
        self.statuses.setdefault(family, {})["running"] = True
        return {"started": True, "running": True, "family": family}

    def stop(self, family):
        self.calls.append(("stop", family))
        self.statuses.setdefault(family, {})["running"] = False
        return {"stopped": True, "running": False, "family": family}

    def logs(self, family, tail=200):
        return f"{family} log line"

    def wait_ready(self, family, timeout=300.0):
        return True


class FakeCompose:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls: list[tuple] = []

    def list_stack(self):
        return list(self.rows)

    def service_op(self, service, op):
        self.calls.append((op, service))
        return {"ok": True, "service": service, "op": op}

    def up(self, services=None):
        self.calls.append(("up", services))
        return {"ok": True, "op": "up"}

    def down(self, row):
        self.calls.append(("down", row))
        return {"ok": True, "op": "down"}

    def logs(self, service, tail=200):
        return f"{service.service} compose log"


def _models_http(body: dict, code: int = 200):
    def _get(url):
        assert url.endswith("/v1/models")
        return code, json.dumps(body).encode()
    return _get


def test_refresh_builds_engine_rows_offline(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    store.refresh()
    families = [row.family for row in store.engines]
    assert "qwen3-asr" in families and "kyutai-stt" in families
    assert all(row.running is False for row in store.engines)
    assert store.last_message == "" or isinstance(store.last_message, str)


def test_engine_running_row_reports_model_identity(tmp_path):
    manager = FakeManager({"cohere-transcribe": {"running": True, "health": "ok"}})
    body = {"data": [{"id": "cohere/x",
                      "capabilities": {"provenance": {"model": "CohereLabs/cohere-transcribe-2.0-vllm"}}}]}
    store = Store(manager=manager, compose=FakeCompose(),
                  state_path=tmp_path / "desired.json",
                  http_get=_models_http(body))
    store.refresh()
    row = next(r for r in store.engines if r.family == "cohere-transcribe")
    assert row.running is True and row.ready is True
    assert row.model == "CohereLabs/cohere-transcribe-2.0-vllm"


def test_engine_row_unhealthy_when_models_probe_fails(tmp_path):
    manager = FakeManager({"cohere-transcribe": {"running": True}})
    store = Store(manager=manager, compose=FakeCompose(),
                  state_path=tmp_path / "desired.json",
                  http_get=_models_http({}, code=500))
    store.refresh()
    row = next(r for r in store.engines if r.family == "cohere-transcribe")
    assert row.ready is False and row.model is None


def test_compose_inventory_scopes_binding_to_exact_project_and_service(tmp_path):
    from dataclasses import replace

    from factory.active import DEFAULT_TTS_ID

    gateway = StackService("api", "mixed", (), "running", "gateway", "api-id")
    kyutai = StackService("kyutai-stt", "mixed", (), "running", "kyutai", "stt-id")
    qwen = StackService("vllm-tts", "mixed", (), "running", "qwen", "tts-id", device="cuda")
    legacy = replace(qwen, project="legacy", state="exited", container_id="legacy-id", health="healthy")
    compose = FakeCompose([gateway, kyutai, qwen, legacy])
    inventory = {"inventory": {"data": [
        {"id": "qwen3-tts", "role": "tts", "model": DEFAULT_TTS_ID, "status": "ready", "default": True},
        {"id": "kyutai-stt", "role": "stt", "model": "kyutai/stt-1b-en_fr-trfs", "status": "ready"},
    ]}, "hosts": {"kyutai-stt": "kyutai-stt", "qwen3-tts": "vllm-tts"}}

    def status(target, *, inventory_only):
        assert target is gateway and inventory_only
        return inventory

    compose.gateway_status = status
    store = Store(compose=compose, state_path=tmp_path / "desired.json", docker_runner=_inspect_runner())
    store.refresh()
    by_id = {row.compose_row.container_id: row for role in ("stt", "tts")
             for row in store.engines_for(role) if row.compose_row}
    assert by_id["tts-id"].ready and by_id["tts-id"].binding == "default"
    assert by_id["tts-id"].runtime == "vllm-omni" and by_id["tts-id"].device == "cuda"
    assert by_id["stt-id"].ready and by_id["stt-id"].binding == "bound"
    assert not by_id["legacy-id"].ready and by_id["legacy-id"].binding == "unknown"
    assert store.stack_op(kyutai, "stop")["ok"]
    assert compose.calls == [("stop", kyutai)]

    compose.rows.insert(1, replace(qwen, container="qwen-replica", container_id="replica-id"))
    store.refresh()
    rows = [row for row in store.engines_for("tts") if row.compose_row and row.compose_row.project == "mixed"]
    assert len(rows) == 2 and all(row.binding == "unknown" and row.ready is None for row in rows)
    compose.rows.pop(1)
    inventory["hosts"]["qwen3-tts"] = "external.invalid"
    assert next(row for row in store._compose_engines(compose.rows) if row.compose_row == qwen).model is None


def test_start_stop_delegate_and_note(tmp_path):
    manager = FakeManager()
    store = Store(manager=manager, compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    assert store.start_engine("kyutai-stt", "cpu")["ok"] is True
    assert ("start", "kyutai-stt", "cpu", None) in manager.calls
    assert "start kyutai-stt: ok" in store.last_message
    assert store.stop_engine("kyutai-stt")["ok"] is True
    manager.fail_start.add("granite-turboctc")
    result = store.start_engine("granite-turboctc")
    assert result["ok"] is False


def test_variants_lists_catalog_models(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    variants = store.variants("kyutai-stt")
    assert "kyutai/stt-1b-en_fr-trfs" in variants
    assert "kyutai/stt-2.6b-en-trfs" in variants


def test_selection_save_load_roundtrip_and_validation(tmp_path):
    path = tmp_path / "desired.json"
    store = Store(manager=FakeManager(), compose=FakeCompose(), state_path=path)
    assert store.set_slot("stt", "Qwen/Qwen3-ASR-0.6B-hf")["ok"] is True
    assert store.set_slot("tts", "Qwen/Qwen3-ASR-0.6B-hf")["ok"] is False  # wrong role
    assert store.set_slot("nope", "x")["ok"] is False
    assert store.set_device("stt", "cpu")["ok"] is True
    assert store.set_device("stt", "tpu")["ok"] is False
    assert store.set_llm("  ")["ok"] is False
    assert store.set_llm("gpt-4o-mini")["ok"] is True
    assert store.save_selection()["ok"] is True
    reloaded = Store(manager=FakeManager(), compose=FakeCompose(), state_path=path)
    assert reloaded.selection.stt_id == "Qwen/Qwen3-ASR-0.6B-hf"
    assert reloaded.selection.stt_device == "cpu"
    assert reloaded.selection.llm_model == "gpt-4o-mini"
    preview = reloaded.plan_preview()
    assert preview["ok"] is True and isinstance(preview["actions"], list)
    assert reloaded.set_slot("tts", None)["ok"]
    assert reloaded.save_selection()["ok"]
    assert Store(state_path=path).selection.tts_id is None


def test_plan_preview_reports_errors(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    store.selection = store.selection.__class__(
        "no/such-model", store.selection.tts_id, store.selection.llm_model,
        store.selection.stt_device, store.selection.tts_device)
    preview = store.plan_preview()
    assert preview["ok"] is False and preview["errors"]


def test_write_override_creates_file(tmp_path):
    out = tmp_path / "compose.factory.yaml"
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    result = store.write_override(str(out))
    assert result["ok"] is True and out.is_file()
    assert "services:" in out.read_text()


def test_stack_actions_delegate(tmp_path):
    compose = FakeCompose()
    store = Store(manager=FakeManager(), compose=compose,
                  state_path=tmp_path / "desired.json")
    row = StackService("api", "example", ())
    assert store.stack_op(row, "restart")["ok"] is True
    assert ("restart", row) in compose.calls
    assert store.stack_op(row, "up")["ok"] is True
    assert store.stack_down(row)["ok"] is True
    assert store.stack_logs(row) == "api compose log"


def test_gpu_summary_parses_nvidia_smi():
    info = gpu_summary(runner=lambda cmd: "4096, 24564\n")
    assert info.available is True and info.text == "GPU 4G/24G"
    assert gpu_summary(runner=lambda cmd: (_ for _ in ()).throw(OSError())) \
        .available is False
    assert gpu_summary(runner=lambda cmd: "garbage").available is False


def test_cli_tui_subcommand_calls_console(monkeypatch, capsys):
    from factory import cli

    seen: dict = {}

    def _fake_main(argv):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr("factory.tui.app.main", _fake_main)
    assert cli.main(["tui", "--state-path", "/tmp/x.json", "--refresh", "2"]) == 0
    assert seen["argv"] == ["--state-path", "/tmp/x.json", "--refresh", "2.0"]


def test_store_never_raises_on_broken_backends(tmp_path):
    class _Boom:
        def __getattr__(self, _name):
            raise AssertionError("must not be called")

    class _BoomCompose:
        def list_stack(self):
            raise OSError("daemon down")

    store = Store(manager=_Boom(), compose=_BoomCompose(),
                  state_path=tmp_path / "desired.json")
    store.refresh()  # engine rows fail -> noted, not raised
    assert store.stack_error == "Stack discovery failed: daemon down"
    assert store.stack == []


def _inspect_runner(present=True):
    class _Result:
        def __init__(self):
            self.returncode = 0 if present else 1
            self.stdout = ""
            self.stderr = ""

    def _run(cmd):
        assert cmd[:3] == ["docker", "image", "inspect"]
        return _Result()

    return _run


def test_engine_rows_report_image_presence(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json",
                  docker_runner=_inspect_runner(True))
    store.refresh()
    assert store.engines, "expected engine rows"
    assert all(row.image_present is True for row in store.engines)
    absent = Store(manager=FakeManager(), compose=FakeCompose(),
                   state_path=tmp_path / "desired.json",
                   docker_runner=_inspect_runner(False))
    absent.refresh()
    assert all(row.image_present is False for row in absent.engines)


def test_restart_engine_stops_then_starts(tmp_path):
    manager = FakeManager()
    store = Store(manager=manager, compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    assert store.restart_engine("kyutai-stt", device="cpu")["ok"] is True
    assert manager.calls[0][0] == "stop" and manager.calls[1][0] == "start"
    assert manager.calls[1][2] == "cpu"


def test_build_engine_records_log_and_note(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json",
                  docker_runner=_inspect_runner(True))

    class _Build:
        def __init__(self):
            self.returncode = 0
            self.stdout = "BUILD LOG TAIL"
            self.stderr = ""

        def __call__(self, cmd):
            assert cmd[:2] == ["docker", "build"]
            return self

    store._docker_runner = _Build()
    store.refresh()
    result = store.build_engine("kyutai-stt")
    assert result["ok"] is True and result["tag"] == "engines/kyutai-stt"
    assert store.build_logs["kyutai-stt"] == "BUILD LOG TAIL"
    assert "build kyutai-stt: ok" in store.last_message


def test_build_engine_failure_paths(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json",
                  docker_runner=_inspect_runner(True))
    store.refresh()
    unknown = store.build_engine("no-such-family")
    assert unknown["ok"] is False
    assert "no-such-family" in store.build_logs


def test_family_roles_covers_all_engine_families(tmp_path):
    from factory.tui.store import family_roles

    roles = family_roles()
    assert roles["kyutai-stt"] == "stt"
    assert roles["qwen3-asr"] == "stt"
    assert roles["pocket-tts"] == "tts"
    assert roles["libra-tts"] == "tts"
    assert set(roles) >= {"cohere-transcribe", "faster-whisper",
                          "granite-turboctc", "nemotron-streaming"}


def test_engines_for_splits_stt_tts(tmp_path):
    store = Store(manager=FakeManager(), compose=FakeCompose(),
                  state_path=tmp_path / "desired.json")
    store.refresh()
    stt = {r.family for r in store.engines_for("stt")}
    tts = {r.family for r in store.engines_for("tts")}
    assert stt and tts and not (stt & tts)
    assert "kyutai-stt" in stt and "pocket-tts" in tts
    assert len(stt) + len(tts) == len(store.engines)
    assert store.engines_for("nope") == []


def test_same_name_conflict_does_not_remove_a_container(tmp_path):
    class Collision(FakeManager):
        def start(self, family, device="auto", model_id=None):
            self.calls.append(("start", family, device, model_id))
            return {"started": False, "error": "container name is already in use"}

    manager = Collision()
    store = Store(manager=manager, compose=FakeCompose(), state_path=tmp_path / "state.json")
    result = store.start_engine("kyutai-stt", "cpu")
    assert not result["ok"]
    assert "already in use" in store.last_message
    assert [call[0] for call in manager.calls] == ["start"]


def test_build_and_start_respects_build_failure(tmp_path, monkeypatch):
    from unittest.mock import Mock

    manager = FakeManager()
    store = Store(manager=manager, compose=FakeCompose(), state_path=tmp_path / "state.json")
    build = Mock(side_effect=[{"ok": False, "error": "build failed"}, {"ok": True}])
    monkeypatch.setattr(store, "build_engine", build)
    model = "kyutai/stt-2.6b-en-trfs"
    assert not store.build_and_start_engine("kyutai-stt", "cpu", model)["ok"]
    assert not manager.calls
    assert store.build_and_start_engine("kyutai-stt", "cpu", model)["ok"]
    assert manager.calls == [("start", "kyutai-stt", "cpu", model)]


def test_harness_reports_model_separately_from_readiness(tmp_path, monkeypatch):
    manager = FakeManager({"kyutai-stt": {"running": True}})

    def probe(url):
        if url.endswith("/ready"):
            return 503, b""
        return 200, b'{"data":[{"id":"kyutai/stt-1b-en_fr-trfs"}]}'

    store = Store(manager=manager, compose=FakeCompose(), state_path=tmp_path / "state.json",
                  http_get=probe, docker_runner=_inspect_runner())
    store.refresh()
    row = next(r for r in store.engines if r.family == "kyutai-stt")
    assert row.ready is False and row.model == "kyutai/stt-1b-en_fr-trfs"
    row.pending_model = "kyutai/stt-2.6b-en-trfs"
    row.pending_device = "cpu"
    monkeypatch.setattr(store, "_http_get", lambda url: (0, b""))
    store.refresh()
    row = next(r for r in store.engines if r.family == "kyutai-stt")
    assert row.ready is None and row.model is None
    assert row.pending_device == "cpu" and row.pending_model == "kyutai/stt-2.6b-en-trfs"
