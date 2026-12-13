"""S06: GPU arbiter conflict matrix + thread-safety smoke (stdlib-only)."""

from __future__ import annotations

import threading

from factory.services import GpuArbiter
from factory.services.gpu import (
    CPU_OK_ALWAYS,
    EXCLUSIVE_GPU,
    RESIDENT,
    GpuDecision,
    GpuRequest,
)


def test_sets_match_device_policy() -> None:
    assert {"voxtral", "qwen3-tts"} == RESIDENT
    assert {
        "cohere-transcribe",
        "nemotron-streaming",
        "qwen3-asr",
        "granite-turboctc",
        "libra-tts",
        "kyutai-stt",
    } == EXCLUSIVE_GPU
    assert {"faster-whisper", "pocket-tts"} == CPU_OK_ALWAYS


def test_request_defaults_and_decision_codes() -> None:
    assert GpuRequest("voxtral").device == "cpu"
    assert GpuDecision(True, "ok", "").code == "ok"


def test_cpu_always_allowed_alongside_anything() -> None:
    busy = {"voxtral": "cuda", "qwen3-tts": "cuda", "nemotron-streaming": "cuda"}
    arb = GpuArbiter()
    for family in list(CPU_OK_ALWAYS) + ["qwen3-asr", "granite-turboctc", "libra-tts", "kyutai-stt"]:
        d = arb.can_start(family, "cpu", active=busy)
        assert d.allowed is True and d.code == "ok", family


def test_resident_second_start_ok() -> None:
    arb = GpuArbiter()
    d = arb.can_start("qwen3-tts", "cuda", active={"voxtral": "cuda"})
    assert d.allowed is True and d.code == "ok"


def test_resident_while_exclusive_allowed_with_warning() -> None:
    arb = GpuArbiter()
    d = arb.can_start("voxtral", "cuda", active={"nemotron-streaming": "cuda"})
    assert d.allowed is True and d.code == "ok"
    assert d.hint, "resident-while-exclusive must carry a warning hint"


def test_exclusive_denied_when_resident_active() -> None:
    arb = GpuArbiter()
    d = arb.can_start("nemotron-streaming", "cuda", active={"voxtral": "cuda"})
    assert d.allowed is False and d.code == "engine_overloaded"
    assert "voxtral" in d.hint
    assert "--device cpu" in d.hint
    assert "unload" in d.hint.lower()


def test_exclusive_denied_when_other_exclusive_active() -> None:
    arb = GpuArbiter()
    d = arb.can_start("qwen3-asr", "cuda", active={"nemotron-streaming": "cuda"})
    assert d.allowed is False and d.code == "engine_overloaded"
    assert "nemotron-streaming" in d.hint
    assert "--device cpu" in d.hint


def test_exclusive_allowed_when_gpu_free() -> None:
    arb = GpuArbiter()
    assert arb.can_start("nemotron-streaming", "cuda", active={}).allowed is True
    assert arb.can_start("cohere-transcribe", "cuda").allowed is True


def test_cpu_capable_cuda_requests_still_exclusive() -> None:
    # qwen3-asr / granite-turboctc / libra-tts are cpu-capable in the
    # catalog, but cuda requests take the GPU and are exclusive.
    arb = GpuArbiter()
    for family in ("qwen3-asr", "granite-turboctc", "libra-tts"):
        d = arb.can_start(family, "cuda", active={"qwen3-tts": "cuda"})
        assert d.allowed is False, family
        assert d.code == "engine_overloaded"


def test_exclusive_cpu_allowed_alongside_resident() -> None:
    arb = GpuArbiter()
    active = {"voxtral": "cuda", "qwen3-tts": "cuda"}
    for family in EXCLUSIVE_GPU:
        d = arb.can_start(family, "cpu", active=active)
        assert d.allowed is True and d.code == "ok", family


def test_acquire_release_flow() -> None:
    arb = GpuArbiter()
    assert arb.acquire("voxtral", "cuda").allowed is True
    denied = arb.acquire("nemotron-streaming", "cuda")
    assert denied.allowed is False and denied.code == "engine_overloaded"
    assert "voxtral" in denied.hint and "--device cpu" in denied.hint
    # State unchanged by the denial: snapshot still only the resident.
    assert arb.active_snapshot() == {"voxtral": "cuda"}
    arb.release("voxtral")
    assert arb.active_snapshot() == {}
    assert arb.acquire("nemotron-streaming", "cuda").allowed is True
    assert arb.active_snapshot() == {"nemotron-streaming": "cuda"}
    arb.release("nemotron-streaming")
    assert arb.active_snapshot() == {}


def test_release_unknown_is_noop() -> None:
    arb = GpuArbiter()
    arb.release("no-such-family")
    assert arb.active_snapshot() == {}


def test_explicit_active_overrides_internal() -> None:
    arb = GpuArbiter()
    assert arb.acquire("voxtral", "cuda").allowed is True
    # Explicit empty map ignores the internal resident reservation.
    assert arb.can_start("nemotron-streaming", "cuda", active={}).allowed is True
    # And None (internal) still denies.
    assert arb.can_start("nemotron-streaming", "cuda").allowed is False


def test_snapshot_returns_copy() -> None:
    arb = GpuArbiter()
    arb.acquire("voxtral", "cuda")
    snap = arb.active_snapshot()
    snap["evil"] = "cuda"
    assert "evil" not in arb.active_snapshot()


def test_thread_safety_smoke() -> None:
    arb = GpuArbiter()
    families = sorted(EXCLUSIVE_GPU)
    results: dict[str, bool] = {}
    barrier = threading.Barrier(len(families))

    def _try(family: str) -> None:
        barrier.wait(timeout=5)
        results[family] = arb.acquire(family, "cuda").allowed

    threads = [threading.Thread(target=_try, args=(f,)) for f in families]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert all(not t.is_alive() for t in threads)
    # Atomic check+reserve: exactly one distinct exclusive family wins.
    assert sum(1 for v in results.values() if v) == 1
    assert len(arb.active_snapshot()) == 1
