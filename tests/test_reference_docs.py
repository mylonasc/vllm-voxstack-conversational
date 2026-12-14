"""Reference pages mirror the code (DOC-05).

The CLI page lists every subcommand and the HTTP page every route. These
tests fail when a command/endpoint is added without docs (same idea as
``tests/test_ports_registry.py``): extend the page, not the test.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_cli_docs_cover_every_subcommand() -> None:
    from factory.cli import _build_parser

    text = (ROOT / "website" / "docs" / "cli.md").read_text(encoding="utf-8")
    parser = _build_parser()
    top = parser._subparsers._group_actions[0].choices
    assert set(top) == {
        "list",
        "get",
        "plan",
        "services",
        "active",
        "ports",
        "up",
        "tui",
    }, f"unexpected top-level commands: {sorted(top)}"
    for command in top:
        assert f"## factory {command}" in text, f"cli.md: ## factory {command} missing"
        sub = top[command]._subparsers
        if sub is None:
            continue
        for action in sub._group_actions[0].choices:
            assert action in text, f"cli.md: services subcommand {action!r} missing"


def test_http_docs_cover_every_route() -> None:
    from app.config import Settings
    from app.main import create_app as create_gateway
    from apps.admin.config import AdminSettings
    from apps.admin.main import create_app as create_admin

    text = (ROOT / "website" / "docs" / "http-api.md").read_text(encoding="utf-8")

    admin = create_admin(
        AdminSettings(
            _env_file=None,
            supervisor_url="http://127.0.0.1:1",
            supervisor_tts_url="http://127.0.0.1:1",
            vllm_url="http://127.0.0.1:1",
            vllm_tts_url="http://127.0.0.1:1",
            request_timeout=5.0,
            control_timeout=5.0,
            logs_default_lines=200,
        )
    )
    admin_paths = {
        r.path
        for r in admin.routes
        if hasattr(r, "path") and r.path.startswith("/api/")
    }
    assert admin_paths, "no admin /api/* routes found"
    for path in sorted(admin_paths):
        assert path in text, f"http-api.md: admin route {path} missing"

    gateway = create_gateway(
        Settings(
            _env_file=None,
            vllm_base_url="http://127.0.0.1:1",
            served_model="test-model",
        )
    )
    gateway_paths = {
        getattr(r, "path", "")
        for r in gateway.routes
        if hasattr(r, "path")
        and (getattr(r, "path", "").startswith(("/v1/", "/engines", "/ready", "/health")))
    }
    assert gateway_paths, "no gateway speech routes found"
    for path in sorted(gateway_paths):
        # Starlette converters ({path:path}) read better shortened in docs.
        short = re.sub(r"\{(\w+):[^}]*\}", r"{\1}", path)
        assert short in text, f"http-api.md: gateway route {short} missing"
