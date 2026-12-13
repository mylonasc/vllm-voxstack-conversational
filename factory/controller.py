"""Factory controller (S07): validate / plan / apply (dry-run).

Stdlib-only in ``factory/``: no httpx/docker calls. Pure plan + validate;
:class:`FakeBackend` records actions for offline apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Selection:
    """Desired STT/TTS (+LLM name) selection."""

    stt_id: str | None = None
    tts_id: str | None = None
    llm_model: str | None = "gpt-4o"
    stt_device: str = "cpu"
    tts_device: str = "cpu"
    stt_overrides: dict | None = None
    tts_overrides: dict | None = None


@dataclass(frozen=True)
class Action:
    """One orchestration step."""

    kind: str
    detail: dict

    def __post_init__(self) -> None:
        if self.kind not in (
            "stop_service",
            "start_service",
            "supervisor_load",
            "wait_ready",
        ):
            raise ValueError(f"unknown action kind {self.kind!r}")


def _norm_device(device: Any) -> str:
    if not isinstance(device, str) or not device:
        return "cpu"
    return device.strip().lower()


def _family_of(spec: Any) -> str:
    try:
        serving = getattr(spec, "serving", None)
        if serving is not None and getattr(serving, "family", None):
            return str(serving.family)
    except Exception:
        pass
    try:
        return str(getattr(spec, "family", "") or "")
    except Exception:
        return ""


def _gpu_class_of(spec: Any) -> str:
    try:
        serving = getattr(spec, "serving", None)
        if serving is not None and getattr(serving, "gpu_class", None):
            return str(serving.gpu_class)
    except Exception:
        pass
    return "cpu"


def _supervisor_target(slot: str, spec: Any) -> str:
    # Compose supervisors: STT slot -> vllm:8001, TTS slot -> vllm-tts:8001.
    # Family fallback keeps voxtral/qwen3-tts stable if slots ever change.
    if slot == "tts":
        return "vllm-tts:8001"
    if slot == "stt":
        return "vllm:8001"
    fam = _family_of(spec)
    if fam == "qwen3-tts":
        return "vllm-tts:8001"
    return "vllm:8001"


def validate(sel: Selection) -> list[dict]:
    """Validate a selection; return [{"code", "message"}] (empty when ok).

    Codes: ``unsupported_capability`` (unknown id / role mismatch / bad
    llm), ``engine_overloaded`` (GPU conflict with hint mirroring
    ``factory.services.gpu``), ``internal`` (unexpected failure).
    Voice/language checks live in S02 and are not repeated here.
    """
    from factory.catalog import get_model
    from factory.services.gpu import EXCLUSIVE_GPU, RESIDENT, GpuArbiter

    errors: list[dict] = []
    try:
        stt_spec = None
        tts_spec = None
        if sel.stt_id is not None:
            stt_spec = get_model(sel.stt_id)
            if stt_spec is None:
                errors.append(
                    {
                        "code": "unsupported_capability",
                        "message": f"unknown stt model {sel.stt_id!r}",
                    }
                )
            elif getattr(stt_spec, "role", None) != "stt":
                errors.append(
                    {
                        "code": "unsupported_capability",
                        "message": (
                            f"stt slot requires role 'stt', got "
                            f"{getattr(stt_spec, 'role', None)!r} for "
                            f"{sel.stt_id!r}"
                        ),
                    }
                )
        if sel.tts_id is not None:
            tts_spec = get_model(sel.tts_id)
            if tts_spec is None:
                errors.append(
                    {
                        "code": "unsupported_capability",
                        "message": f"unknown tts model {sel.tts_id!r}",
                    }
                )
            elif getattr(tts_spec, "role", None) != "tts":
                errors.append(
                    {
                        "code": "unsupported_capability",
                        "message": (
                            f"tts slot requires role 'tts', got "
                            f"{getattr(tts_spec, 'role', None)!r} for "
                            f"{sel.tts_id!r}"
                        ),
                    }
                )
        llm = sel.llm_model
        if llm is not None and (
            not isinstance(llm, str) or not llm.strip()
        ):
            errors.append(
                {
                    "code": "unsupported_capability",
                    "message": f"unsupported llm model {llm!r}",
                }
            )

        # GPU arbitration without mutating any global arbiter: build the
        # active GPU map from this selection alone. Resident vLLM families
        # always hold the GPU (vLLM has no CPU mode); exclusive families
        # hold it only when requested with device == "cuda".
        slot_specs: list[tuple[Any, str]] = []
        if stt_spec is not None and getattr(stt_spec, "role", None) == "stt":
            slot_specs.append((stt_spec, sel.stt_device))
        if tts_spec is not None and getattr(tts_spec, "role", None) == "tts":
            slot_specs.append((tts_spec, sel.tts_device))

        gpu_users: dict[str, str] = {}
        for spec, device in slot_specs:
            fam = _family_of(spec)
            if not fam:
                continue
            gc = _gpu_class_of(spec)
            norm = _norm_device(device)
            is_resident = (fam in RESIDENT) or (gc == "resident")
            is_exclusive = (fam in EXCLUSIVE_GPU) or (gc == "exclusive-gpu")
            if is_resident or (is_exclusive and norm == "cuda"):
                gpu_users[fam] = "cuda"

        # Device support: cohere-transcribe is a dedicated vLLM image and
        # needs the GPU; a CPU request would silently produce a broken
        # deployment (no --gpus, vLLM OOM/fail). Reject up front.
        for spec, device in slot_specs:
            fam = _family_of(spec)
            if fam == "cohere-transcribe" and _norm_device(device) != "cuda":
                errors.append(
                    {
                        "code": "unsupported_capability",
                        "message": (
                            "cohere-transcribe needs device 'cuda' (dedicated "
                            "vLLM image); retry with --stt-device cuda after "
                            "stopping the resident vLLM pair, or pick a "
                            "CPU-first STT engine."
                        ),
                    }
                )

        arb = GpuArbiter()
        seen: set[str] = set()
        for spec, device in slot_specs:
            fam = _family_of(spec)
            if not fam or fam in seen:
                continue
            gc = _gpu_class_of(spec)
            norm = _norm_device(device)
            is_exclusive = (fam in EXCLUSIVE_GPU) or (gc == "exclusive-gpu")
            if not (is_exclusive and norm == "cuda"):
                continue
            seen.add(fam)
            others = {k: v for k, v in gpu_users.items() if k != fam}
            try:
                decision = arb.can_start(fam, "cuda", active=others)
            except Exception as exc:  # pragma: no cover - defensive
                errors.append({"code": "internal", "message": str(exc)})
                continue
            if not decision.allowed:
                errors.append(
                    {
                        "code": "engine_overloaded",
                        "message": decision.hint
                        or f"GPU busy; cannot start {fam} on cuda",
                    }
                )
    except Exception as exc:  # pragma: no cover - defensive
        return [{"code": "internal", "message": str(exc)}]
    return errors


def plan(sel: Selection) -> list[Action]:
    """Build the deterministic action list for a selection (pure).

    Order: stop_service -> supervisor_load -> start_service -> wait_ready.
    LLM produces no actions. Empty selection (no stt/tts) yields [].
    """
    from factory.catalog import get_model
    from factory.runtimes import get_driver
    from factory.services.gpu import EXCLUSIVE_GPU

    if sel.stt_id is None and sel.tts_id is None:
        return []

    stt_spec = get_model(sel.stt_id) if sel.stt_id is not None else None
    tts_spec = get_model(sel.tts_id) if sel.tts_id is not None else None

    slots: list[tuple[str, Any, str, dict | None]] = [
        ("stt", stt_spec, sel.stt_device, sel.stt_overrides),
        ("tts", tts_spec, sel.tts_device, sel.tts_overrides),
    ]

    stops: list[Action] = []
    loads: list[Action] = []
    starts: list[Action] = []
    waits: list[Action] = []
    seen_stop: set[str] = set()

    for slot, spec, device, overrides in slots:
        if spec is None:
            continue
        fam = _family_of(spec)
        if not fam:
            continue
        gc = _gpu_class_of(spec)
        norm = _norm_device(device)
        is_exclusive = (fam in EXCLUSIVE_GPU) or (gc == "exclusive-gpu")
        runtime = getattr(spec, "runtime", None)
        # (1) stops for exclusive-cuda families (clean restart before start/load).
        if is_exclusive and norm == "cuda" and fam not in seen_stop:
            seen_stop.add(fam)
            stops.append(Action("stop_service", {"family": fam}))
        # (2) supervisor loads for vLLM runtimes (resident pair + swap-in).
        if runtime in ("vllm", "vllm-omni"):
            target = _supervisor_target(slot, spec)
            try:
                payload = get_driver(spec).supervisor_payload(spec, overrides)
            except Exception:
                continue
            loads.append(
                Action("supervisor_load", {"target": target, "payload": payload})
            )
        # (3) docker starts for custom-harness families.
        elif runtime == "custom-harness":
            starts.append(
                Action("start_service", {"family": fam, "device": norm})
            )
        # external-api / unknown runtimes: no local action.

    # (4) waits for every load/start, loads first for determinism.
    for act in loads:
        target = act.detail.get("target")
        waits.append(Action("wait_ready", {"target": target}))
    for act in starts:
        waits.append(Action("wait_ready", {"family": act.detail.get("family")}))

    return stops + loads + starts + waits


class FakeBackend:
    """In-memory backend: records applied actions, always ok."""

    def __init__(self) -> None:
        self.applied: list[Action] = []

    def apply(self, actions: list[Action]) -> list[dict]:
        results: list[dict] = []
        for action in actions:
            self.applied.append(action)
            results.append({"action": action, "ok": True})
        return results


def apply_selection(
    sel: Selection,
    backend: FakeBackend | None = None,
    dry_run: bool = True,
) -> dict:
    """Validate then plan/apply.

    Invalid -> {"errors": [...]}. Valid + dry_run -> {"actions": plan}
    without side effects. Valid + not dry_run -> apply via ``backend``
    (default fresh :class:`FakeBackend`) and return
    {"actions": ..., "results": ...}.
    """
    errors = validate(sel)
    if errors:
        return {"errors": errors}
    actions = plan(sel)
    if dry_run:
        return {"actions": actions}
    be = backend if backend is not None else FakeBackend()
    results = be.apply(actions)
    return {"actions": actions, "results": results}


__all__ = [
    "Selection",
    "Action",
    "validate",
    "plan",
    "FakeBackend",
    "apply_selection",
]
