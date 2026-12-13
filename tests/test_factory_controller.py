"""S07: controller validate/plan/apply (dry-run)."""

from __future__ import annotations

from factory.catalog import get_model
from factory.controller import (
    Action,
    FakeBackend,
    Selection,
    apply_selection,
    plan,
    validate,
)
from factory.runtimes import get_driver

VOXTRAL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
QWEN06_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
NEMOTRON_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
GRANITE_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"


def test_validate_ok_default_auto() -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID)
    assert sel.stt_device == "auto" and sel.tts_device == "auto"
    assert validate(sel) == []


def test_validate_unknown_id() -> None:
    sel = Selection(stt_id="no/such-model", tts_id=QWEN06_ID)
    errors = validate(sel)
    assert errors, "unknown id must error"
    assert any(e["code"] == "unsupported_capability" for e in errors)
    assert all(set(e) >= {"code", "message"} for e in errors)

    sel2 = Selection(stt_id=VOXTRAL_ID, tts_id="no/such-model")
    assert any(
        e["code"] == "unsupported_capability" for e in validate(sel2)
    )


def test_validate_role_mismatch() -> None:
    # TTS id in the STT slot (and vice versa) must error.
    sel = Selection(stt_id=QWEN06_ID, tts_id=QWEN06_ID)
    errors = validate(sel)
    assert any(e["code"] == "unsupported_capability" for e in errors)

    sel2 = Selection(stt_id=VOXTRAL_ID, tts_id=VOXTRAL_ID)
    errors2 = validate(sel2)
    assert any(e["code"] == "unsupported_capability" for e in errors2)


def test_validate_llm_empty() -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID, llm_model="")
    assert any(
        e["code"] == "unsupported_capability" for e in validate(sel)
    )
    assert validate(Selection(stt_id=VOXTRAL_ID, llm_model="gpt-4o")) == []
    assert validate(Selection(stt_id=VOXTRAL_ID, llm_model=None)) == []


def test_validate_exclusive_cuda_conflict_with_resident() -> None:
    # nemotron on cuda (exclusive) vs resident qwen3-tts -> overloaded.
    # tts keeps the default cpu device: residents always hold the GPU.
    sel = Selection(
        stt_id=NEMOTRON_ID, stt_device="cuda", tts_id=QWEN06_ID
    )
    errors = validate(sel)
    assert errors, "exclusive-cuda vs resident must error"
    assert any(e["code"] == "engine_overloaded" for e in errors)
    hint = next(
        e["message"] for e in errors if e["code"] == "engine_overloaded"
    )
    assert hint, "overload must carry a hint"
    assert "--device cpu" in hint
    assert "unload" in hint.lower() or "GPU busy" in hint


def test_validate_two_exclusive_cuda_denied() -> None:
    # Libra on cpu coexists with nemotron on cuda (cpu never takes the GPU).
    sel_cpu = Selection(
        stt_id=NEMOTRON_ID, stt_device="cuda", tts_id="Ekam/Libra-TTS"
    )
    assert validate(sel_cpu) == []
    # Both on cuda -> two distinct exclusive families at once -> overload.
    sel2 = Selection(
        stt_id=NEMOTRON_ID,
        stt_device="cuda",
        tts_id="Ekam/Libra-TTS",
        tts_device="cuda",
    )
    errors = validate(sel2)
    assert any(e["code"] == "engine_overloaded" for e in errors)


def test_validate_exclusive_cpu_coexists() -> None:
    sel = Selection(
        stt_id=NEMOTRON_ID, stt_device="cpu", tts_id=QWEN06_ID
    )
    assert validate(sel) == []


def _kinds(actions: list[Action]) -> list[str]:
    return [a.kind for a in actions]


def test_plan_ordering_switch_custom_plus_resident() -> None:
    sel = Selection(
        stt_id=NEMOTRON_ID, stt_device="cuda", tts_id=QWEN06_ID
    )
    actions = plan(sel)
    kinds = _kinds(actions)
    assert "stop_service" in kinds
    assert "supervisor_load" in kinds
    assert "start_service" in kinds
    assert "wait_ready" in kinds
    # stop -> load -> start -> wait (all waits after all starts).
    first = {k: kinds.index(k) for k in ("stop_service", "supervisor_load", "start_service", "wait_ready")}
    assert first["stop_service"] < first["supervisor_load"]
    assert first["supervisor_load"] < first["start_service"]
    assert first["start_service"] < first["wait_ready"]
    last_start = max(i for i, k in enumerate(kinds) if k == "start_service")
    first_wait = min(i for i, k in enumerate(kinds) if k == "wait_ready")
    assert last_start < first_wait
    # stop detail carries the exclusive family.
    stops = [a for a in actions if a.kind == "stop_service"]
    assert {a.detail["family"] for a in stops} == {"nemotron-streaming"}
    # start detail carries family + device.
    starts = [a for a in actions if a.kind == "start_service"]
    assert starts and starts[0].detail["family"] == "nemotron-streaming"
    assert starts[0].detail["device"] == "cuda"
    # load targets the TTS supervisor.
    loads = [a for a in actions if a.kind == "supervisor_load"]
    assert len(loads) == 1
    assert loads[0].detail["target"] == "vllm-tts:8001"


def test_plan_supervisor_payload_byte_matches() -> None:
    sel = Selection(
        stt_id=VOXTRAL_ID,
        tts_id=QWEN06_ID,
        stt_overrides={"max_model_len": 2048},
    )
    actions = plan(sel)
    loads = [a for a in actions if a.kind == "supervisor_load"]
    assert len(loads) == 2
    by_target = {a.detail["target"]: a.detail["payload"] for a in loads}
    stt_spec = get_model(VOXTRAL_ID)
    tts_spec = get_model(QWEN06_ID)
    assert stt_spec is not None and tts_spec is not None
    assert by_target["vllm:8001"] == get_driver(stt_spec).supervisor_payload(
        stt_spec, {"max_model_len": 2048}
    )
    assert by_target["vllm-tts:8001"] == get_driver(tts_spec).supervisor_payload(
        tts_spec, None
    )


def test_plan_empty_and_llm_only() -> None:
    assert plan(Selection(stt_id=None, tts_id=None)) == []
    assert (
        plan(Selection(stt_id=None, tts_id=None, llm_model="gpt-4o")) == []
    )
    # LLM produces no actions: STT-only plan has no llm trace.
    actions = plan(Selection(stt_id=GRANITE_ID, tts_id=None))
    assert actions
    assert all("gpt" not in str(a.detail) for a in actions)


def test_dry_run_no_side_effects() -> None:
    sel = Selection(
        stt_id=NEMOTRON_ID, stt_device="cpu", tts_id=QWEN06_ID
    )
    assert validate(sel) == []
    backend = FakeBackend()
    out = apply_selection(sel, backend=backend, dry_run=True)
    assert "actions" in out and "errors" not in out
    assert out["actions"] == plan(sel)
    assert backend.applied == [], "dry-run must not touch the backend"


def test_apply_records_when_not_dry_run() -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID)
    backend = FakeBackend()
    out = apply_selection(sel, backend=backend, dry_run=False)
    assert out["actions"] == plan(sel)
    assert len(backend.applied) == len(out["actions"])
    assert all(r["ok"] is True for r in out["results"])
    assert [r["action"] for r in out["results"]] == backend.applied


def test_apply_selection_invalid_returns_errors() -> None:
    sel = Selection(stt_id="no/such-model", tts_id=None)
    backend = FakeBackend()
    out = apply_selection(sel, backend=backend, dry_run=True)
    assert "errors" in out
    assert backend.applied == []
    out2 = apply_selection(sel, backend=backend, dry_run=False)
    assert "errors" in out2
    assert backend.applied == []


def test_action_kind_validation() -> None:
    import pytest

    with pytest.raises(ValueError):
        Action("reboot", {})


def test_cohere_requires_cuda_device() -> None:
    sel = Selection(stt_id="CohereLabs/cohere-transcribe-2.0-vllm", stt_device="cpu")
    errors = validate(sel)
    assert any(
        e["code"] == "unsupported_capability" and "cuda" in e["message"]
        for e in errors
    )
    sel_cuda = Selection(
        stt_id="CohereLabs/cohere-transcribe-2.0-vllm", stt_device="cuda"
    )
    # cuda alone (no residents in the same selection) validates ok.
    assert validate(sel_cuda) == []
