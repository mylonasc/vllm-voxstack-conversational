"""Deploy image consistency (arch-debt P0).

Guards the container boot wiring: COPY destinations must match the
``apps.*`` uvicorn entrypoints, the admin image must ship the factory
closure (factory + supervisor + engine ports/capabilities), and the vLLM
entrypoint must target the renamed supervisor module.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> str:
    return (ROOT / "deploy" / name).read_text(encoding="utf-8")


def test_admin_copies_match_entrypoint() -> None:
    text = _read("Dockerfile.admin")
    assert 'CMD ["uvicorn", "apps.admin.main:app"' in text
    assert "COPY apps/__init__.py ./apps/__init__.py" in text
    assert "COPY apps/admin ./apps/admin" in text
    # factory closure: runtimes lazily imports the supervisor, catalog needs
    # engine ports + capability records.
    assert "COPY apps/supervisor ./apps/supervisor" in text
    assert "COPY factory ./factory" in text
    assert "COPY engines" in text
    assert "COPY apps/admin ./admin" not in text


def test_agent_copies_match_entrypoint() -> None:
    text = _read("Dockerfile.agent")
    assert 'CMD ["uvicorn", "apps.agent.main:app"' in text
    assert "COPY apps/__init__.py ./apps/__init__.py" in text
    assert "COPY apps/agent ./apps/agent" in text
    assert "COPY apps/agent ./agent" not in text


def test_vllm_entrypoint_targets_renamed_supervisor() -> None:
    text = _read("Dockerfile.vllm")
    assert "COPY apps/supervisor /opt/vllm-supervisor" in text
    assert "/opt/vllm-supervisor/vllm_supervisor.py" in text
    assert "/opt/vllm-supervisor/supervisor.py" not in text


def test_factory_does_not_eagerly_import_apps() -> None:
    text = (ROOT / "factory" / "__init__.py").read_text(encoding="utf-8")
    assert "from apps" not in text and "import apps" not in text
    runtimes = (ROOT / "factory" / "runtimes.py").read_text(encoding="utf-8")
    # Lazy import inside functions only; no top-level apps import.
    top_level_apps = [
        line
        for line in runtimes.splitlines()
        if (line.startswith("from apps") or line.startswith("import apps"))
    ]
    assert top_level_apps == [], f"eager apps import: {top_level_apps}"
