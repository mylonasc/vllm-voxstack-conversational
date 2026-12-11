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
