"""Engine images must ship what the harness server imports at startup.

Regression test for the e2e find (2026-12-11): every STT engine image
crashed on boot with ``RuntimeError: Form data requires "python-multipart"``
because the harness registers ``POST /v1/audio/transcriptions`` with
``fastapi.Form`` but no STT Dockerfile installed ``python-multipart``.
The repo venv masks this (``python-multipart`` is a gateway dependency).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Base images that set ENTRYPOINT ["vllm", "serve"] upstream. For those,
# Docker appends CMD to the entrypoint, so CMD must be the model + flags —
# never a shell wrapper (the Cohere outage: CMD ["sh","-c","vllm serve …"]
# served the wrong model for an hour because the entrypoint already
# supplied "vllm serve").
KNOWN_ENTRYPOINT_BASES = ("vllm/vllm-openai",)


def _stt_families() -> list[str]:
    """Families whose server registers an STT handler."""
    out = []
    for server in sorted((ROOT / "engines").glob("*/server.py")):
        try:
            text = server.read_text()
        except OSError:
            continue
        has_stt = "stt_handler" in text and "stt_handler=None" not in text.replace(" ", "")
        if has_stt or "transcriptions" in text:
            out.append(server.parent.name)
    return out


def test_stt_images_ship_python_multipart() -> None:
    missing = []
    for family in _stt_families():
        dockerfile = ROOT / "engines" / family / "Dockerfile"
        assert dockerfile.exists(), f"engines/{family}: no Dockerfile"
        if "python-multipart" not in dockerfile.read_text():
            missing.append(family)
    assert not missing, f"STT images missing python-multipart: {missing}"


def _docker_cmd_lines(text: str) -> list[str]:
    """All effective CMD instructions (line continuations joined)."""
    joined = text.replace("\\\n", " ")
    return [
        line.strip()
        for line in joined.splitlines()
        if line.strip().startswith("CMD")
    ]


def _uses_entrypoint_base(text: str) -> bool:
    lowered = text.lower()
    if any(base in lowered for base in KNOWN_ENTRYPOINT_BASES):
        return True
    # Explicit ENTRYPOINT in the Dockerfile itself also means CMD appends.
    return any(
        line.strip().startswith("ENTRYPOINT") for line in text.splitlines()
    )


def test_cmd_is_exec_form_everywhere() -> None:
    """Shell-form CMD (no JSON array) breaks signal forwarding + env parsing."""
    offenders = []
    for dockerfile in sorted((ROOT / "engines").glob("*/Dockerfile")):
        for line in _docker_cmd_lines(dockerfile.read_text()):
            payload = line[3:].strip()
            # HEALTHCHECK ... CMD ... contains CMD but is not a CMD instruction.
            if line.startswith("HEALTHCHECK") or payload.startswith("python3 -c"):
                continue
            if not payload.startswith("["):
                offenders.append(f"{dockerfile.parent.name}: {line}")
    assert not offenders, f"shell-form CMD found: {offenders}"


def test_entrypoint_base_images_must_not_wrap_cmd_in_shell() -> None:
    """Regression test for the Cohere outage.

    The base image sets ENTRYPOINT ["vllm", "serve"], so Docker appends CMD.
    A CMD of ["sh", "-c", "vllm serve …"] duplicates the entrypoint and
    serves the wrong model/flags. The correct CMD is the model id + flags.
    """
    import json

    for dockerfile in sorted((ROOT / "engines").glob("*/Dockerfile")):
        text = dockerfile.read_text()
        if not _uses_entrypoint_base(text):
            continue
        cmds = _docker_cmd_lines(text)
        # Filter to real CMD instructions (skip HEALTHCHECK lines).
        cmds = [c for c in cmds if not c.startswith("HEALTHCHECK")]
        assert cmds, f"{dockerfile.parent.name}: entrypoint base but no CMD"
        for line in cmds:
            payload = line[3:].strip()
            assert payload.startswith("["), (
                f"{dockerfile.parent.name}: entrypoint base requires exec-form "
                f"CMD, got: {line}"
            )
            argv = json.loads(payload)
            assert argv, f"{dockerfile.parent.name}: empty CMD"
            first = str(argv[0])
            assert first not in {"sh", "vllm", "serve"}, (
                f"{dockerfile.parent.name}: CMD must be model + flags appended "
                f"to ENTRYPOINT ['vllm','serve'], not a command: {line}"
            )
            assert "serve" not in (str(a) for a in argv), (
                f"{dockerfile.parent.name}: CMD duplicates entrypoint: {line}"
            )
