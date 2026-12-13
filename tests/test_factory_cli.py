"""S08: factory CLI + public API + active()."""

from __future__ import annotations

import re

import factory
from factory import active as factory_active
from factory.cli import main

VOXTRAL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
QWEN06_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
NEMOTRON_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
LIBRA_ID = "Ekam/Libra-TTS"
FASTER_WHISPER_ID = "Systran/faster-whisper-base"


def test_public_api_surface() -> None:
    expected = [
        "list_models",
        "get_model",
        "merge_capabilities",
        "validate_voice",
        "validate_language",
        "effective_capabilities",
        "get_driver",
        "describe_family",
        "list_services",
        "docker_run_args",
        "DockerServiceManager",
        "FakeServiceManager",
        "GpuArbiter",
        "DesiredState",
        "save_state",
        "load_state",
        "Selection",
        "Action",
        "validate",
        "plan",
        "apply_selection",
        "FakeBackend",
        "active",
        "ModelSpec",
        "ServingSpec",
        "Role",
        "Runtime",
        "GpuClass",
    ]
    for name in expected:
        assert hasattr(factory, name), name
        assert name in factory.__all__, name


def test_list_returns_zero_and_contains_voxtral(capsys) -> None:
    assert main(["list", "--role", "stt"]) == 0
    out = capsys.readouterr().out
    assert VOXTRAL_ID in out
    lines = out.splitlines()
    assert lines[0].startswith("MODEL")
    assert "ROLE" in lines[0] and "LICENSE" in lines[0]
    # Columns align: every separator sits at the same offset.
    positions = [[m.start() for m in re.finditer(r" \| ", line)] for line in lines]
    assert positions and all(p == positions[0] for p in positions)
    assert any(line.startswith(VOXTRAL_ID) and "stt" in line for line in lines[1:])


def test_list_compatible_only(capsys) -> None:
    assert main(["list", "--compatible-only"]) == 0
    out = capsys.readouterr().out
    assert VOXTRAL_ID in out


def test_get_unknown_returns_two(capsys) -> None:
    assert main(["get", "no/such-model"]) == 2
    err = capsys.readouterr().err
    assert "no/such-model" in err


def test_get_known(capsys) -> None:
    assert main(["get", VOXTRAL_ID]) == 0
    out = capsys.readouterr().out
    assert VOXTRAL_ID in out
    assert "voxtral" in out


def test_plan_default_valid(capsys) -> None:
    rc = main(["plan", "--stt", VOXTRAL_ID, "--tts", QWEN06_ID])
    captured = capsys.readouterr()
    assert rc == 0
    assert "supervisor_load" in captured.out


def test_plan_bare_defaults_valid(capsys) -> None:
    rc = main(["plan"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "supervisor_load" in captured.out


def test_plan_conflicting_exclusive_cuda(capsys) -> None:
    rc = main(
        ["plan", "--stt", NEMOTRON_ID, "--stt-device", "cuda", "--tts", QWEN06_ID]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "engine_overloaded" in captured.out + captured.err


def test_services_list(capsys) -> None:
    assert main(["services", "list"]) == 0
    out = capsys.readouterr().out
    assert "voxtral" in out
    assert "faster-whisper" in out
    lines = out.splitlines()
    assert lines[0].startswith("FAMILY")
    positions = [[m.start() for m in re.finditer(r" \| ", line)] for line in lines]
    assert positions and all(p == positions[0] for p in positions)


def test_truncate_heuristics() -> None:
    from factory.cli import _truncate

    assert _truncate("short", 10) == "short"
    assert _truncate("exact", 5) == "exact"
    # End truncation keeps the head (prose reads left to right).
    assert _truncate("abcdef", 5) == "abcd…"
    # Middle truncation keeps org and variant suffix.
    assert _truncate(
        "ghecko78/Voxtral-Mini-4B-Realtime-2602-FP8-Dynamic", 44, side="middle"
    ) == ("ghecko78/Voxtral-Mini-…time-2602-FP8-Dynamic")
    assert _truncate("ab", 1) == "a"
    assert _truncate("", 10) == ""


def test_ports_remap_marks_row_and_legend(capsys, monkeypatch) -> None:
    monkeypatch.setenv("VOXSTACK_PORT_FASTER_WHISPER", "8029")
    assert main(["ports", "--family", "faster-whisper"]) == 0
    out = capsys.readouterr().out
    assert "8029*" in out
    assert "8019" in out  # container port never changes
    assert out.splitlines()[-1].startswith("* host port remapped")


def test_services_status(capsys) -> None:
    assert main(["services", "status", "voxtral"]) == 0
    out = capsys.readouterr().out
    assert "voxtral" in out
    assert "health_url" in out


def test_services_status_unknown(capsys) -> None:
    assert main(["services", "status", "no-such-family"]) == 2


def test_services_logs(capsys) -> None:
    assert main(["services", "logs", "faster-whisper"]) == 0


def test_active_cli(capsys) -> None:
    assert main(["active"]) == 0
    out = capsys.readouterr().out
    assert VOXTRAL_ID in out
    assert QWEN06_ID in out


def test_active_never_raises_on_missing_files() -> None:
    sel = factory_active(desired_path="/nonexistent/state.json")
    assert sel == {"stt_id": VOXTRAL_ID, "tts_id": QWEN06_ID, "llm_model": "gpt-4o"}


def test_active_never_raises_on_garbage() -> None:
    sel = factory_active(
        desired_path=12345,
        supervisor_status="garbage",
        harness_models=12345,
        agent_settings=["not", "a", "dict"],
    )
    assert sel["stt_id"] == VOXTRAL_ID
    assert sel["tts_id"] == QWEN06_ID
    assert sel["llm_model"] == "gpt-4o"


def test_active_merges_fakes(tmp_path) -> None:
    from factory.services.state import DesiredState, save_state

    desired = tmp_path / "state.json"
    save_state(
        desired,
        DesiredState(stt_id=NEMOTRON_ID, tts_id=LIBRA_ID, llm_model="test-llm"),
    )
    sel = factory_active(
        desired_path=desired,
        supervisor_status={
            "vllm:8001": {"model": VOXTRAL_ID},
            "vllm-tts:8001": {"model": QWEN06_ID},
        },
        harness_models=[{"id": "kyutai/pocket-tts"}],
        agent_settings={},
    )
    # Live supervisor status wins over the desired file for resident slots.
    assert sel["stt_id"] == VOXTRAL_ID
    assert sel["tts_id"] == QWEN06_ID
    assert sel["llm_model"] == "test-llm"


def test_active_agent_settings_win() -> None:
    sel = factory_active(agent_settings={"tts_id": LIBRA_ID, "llm_model": "other-llm"})
    assert sel["tts_id"] == LIBRA_ID
    assert sel["stt_id"] == VOXTRAL_ID
    assert sel["llm_model"] == "other-llm"


def test_main_never_raises(capsys) -> None:
    assert main(["bogus-command"]) == 2
    assert main(["list", "--role", "bogus"]) == 2
    assert main(["plan", "--stt-device", "bogus"]) == 2
    capsys.readouterr()


def test_up_dry_run_prints_yaml(capsys) -> None:
    rc = main(
        ["up", "--stt", FASTER_WHISPER_ID, "--tts", QWEN06_ID, "--dry-run"]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "services:" in out
    assert "faster-whisper" in out
    assert QWEN06_ID in out


def test_up_writes_file(tmp_path, capsys) -> None:
    target = tmp_path / "compose.factory.yaml"
    rc = main(["up", "--stt", FASTER_WHISPER_ID, "--tts", QWEN06_ID, "--out", str(target)])
    assert rc == 0
    text = target.read_text(encoding="utf-8")
    assert "faster-whisper" in text
    assert QWEN06_ID in text


def test_up_invalid_selection_returns_two(capsys) -> None:
    rc = main(["up", "--stt", "no/such-model", "--tts", QWEN06_ID, "--dry-run"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "invalid selection" in err


def test_ports_single_family(capsys) -> None:
    assert main(["ports", "--family", "faster-whisper"]) == 0
    out = capsys.readouterr().out
    assert "faster-whisper" in out
    assert "8019" in out
    assert main(["ports", "--family", "no-such"]) == 2


def test_plan_apply_uses_fake_backend(capsys) -> None:
    """Covers _cmd_plan --apply (FakeBackend) + the applied-results print."""
    rc = main(["plan", "--stt", FASTER_WHISPER_ID, "--tts", QWEN06_ID, "--apply"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "FakeBackend" in out


def test_plan_empty_selection_prints_no_actions(capsys) -> None:
    """Covers the empty-actions branch (no actions, not an error)."""
    import argparse

    from factory.cli import _cmd_plan

    args = argparse.Namespace(
        stt=None, tts=None, llm=None,
        stt_device="cpu", tts_device="cpu",
        apply=False, dry_run=True,
    )
    assert _cmd_plan(args) == 0
    assert "no actions" in capsys.readouterr().out


def test_services_logs_unknown_family_returns_two(capsys) -> None:
    assert main(["services", "logs", "no-such-family"]) == 2
    assert "unknown family" in capsys.readouterr().err


def test_services_unknown_subcommand_returns_two(capsys) -> None:
    import argparse

    from factory.cli import _cmd_services

    args = argparse.Namespace(services_command="bogus", family="x", tail=100)
    assert _cmd_services(args) == 2
    assert "unknown services command" in capsys.readouterr().err


def test_ports_all_families(capsys) -> None:
    assert main(["ports"]) == 0
    out = capsys.readouterr().out
    assert "faster-whisper" in out
    assert out.splitlines()[0].startswith("FAMILY")
    assert "HOST" in out.splitlines()[0]


def test_up_blank_ids_mean_empty_selection(tmp_path, capsys) -> None:
    """Whitespace-only --stt/--tts strings normalize to None (empty override)."""
    target = tmp_path / "compose.factory.yaml"
    rc = main(["up", "--stt", "   ", "--tts", "  ", "--out", str(target)])
    assert rc == 0
    assert "services:" in target.read_text(encoding="utf-8")
    capsys.readouterr()


def test_up_empty_string_ids_mean_empty_selection(tmp_path, capsys) -> None:
    """Empty-string ids are falsy and also normalize to None."""
    import argparse

    from factory.cli import _cmd_up

    target = tmp_path / "compose.factory.yaml"
    args = argparse.Namespace(
        stt="", tts="", llm="gpt-4o",
        stt_device="cpu", tts_device="cpu",
        out=str(target), dry_run=False,
    )
    assert _cmd_up(args) == 0
    assert "services:" in target.read_text(encoding="utf-8")


def test_up_build_failure_returns_two(monkeypatch, capsys) -> None:
    import factory.cli as _cli

    def boom(sel):
        raise RuntimeError("synthetic build failure")

    monkeypatch.setattr(_cli, "build_override", boom, raising=False)
    # _cmd_up imports build_override from factory.compose, so patch there too.
    import factory.compose as _compose

    monkeypatch.setattr(_compose, "build_override", boom)
    assert main(["up", "--stt", FASTER_WHISPER_ID, "--dry-run"]) == 2
    assert "synthetic build failure" in capsys.readouterr().err


def test_main_parse_systemexit_none_returns_zero(monkeypatch) -> None:
    import factory.cli as _cli

    class P:
        def parse_args(self, argv=None):
            raise SystemExit(None)

    monkeypatch.setattr(_cli, "_build_parser", lambda: P())
    assert main(["list"]) == 0


def test_main_parse_error_returns_two(monkeypatch, capsys) -> None:
    import factory.cli as _cli

    def boom():
        raise RuntimeError("synthetic parse failure")

    monkeypatch.setattr(_cli, "_build_parser", boom)
    assert main(["list"]) == 2
    assert "synthetic parse failure" in capsys.readouterr().err


def test_main_outer_exception_returns_two(monkeypatch, capsys) -> None:
    import factory.cli as _cli

    def boom(args):
        raise RuntimeError("synthetic dispatch failure")

    monkeypatch.setattr(_cli, "_cmd_list", boom)
    assert main(["list"]) == 2
    assert "synthetic dispatch failure" in capsys.readouterr().err
