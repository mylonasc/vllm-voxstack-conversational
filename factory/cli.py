"""Factory CLI (S08): offline inspection + dry-run planning.

Stdlib-only (argparse). Every command works without docker or model loads:
``services`` prints static descriptors (ports/URLs, no docker probe) and
``plan`` is pure validate + plan. ``main(argv)`` never raises: usage and
validation failures return 2 with a message on stderr.
"""

from __future__ import annotations

import argparse
import json
import sys

DEFAULT_STT_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
DEFAULT_TTS_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
DEFAULT_LLM_MODEL = "gpt-4o"

# Display caps for tabular output (columns stay aligned by construction).
# IDs truncate in the middle (org prefix and variant suffix both matter);
# prose truncates at the end. Full values are one `get`/`status` away.
ID_MAX_WIDTH = 44
LICENSE_MAX_WIDTH = 40
IMAGE_MAX_WIDTH = 32


def _truncate(text: str, width: int, side: str = "end") -> str:
    """Shorten *text* to *width* chars, marking the cut with `…`.

    `side="middle"` keeps both ends (`org/…variant`); `side="end"` keeps
    the head. Short values pass through untouched.
    """
    if len(text) <= width:
        return text
    if width < 2:
        return text[:width]
    if side == "middle":
        head = (width - 1 + 1) // 2  # ceil: the prefix carries the org
        tail = (width - 1) // 2
        return text[:head] + "…" + (text[len(text) - tail :] if tail else "")
    return text[: width - 1] + "…"


def _format_table(
    headers: list[str],
    rows: list[list[str]],
    limits: dict[int, tuple[int, str]] | None = None,
) -> list[str]:
    """Left-aligned columns joined by ` | ` (header + one line per row).

    *limits* maps a column index to `(max_width, side)`; capped cells are
    truncated first, so every emitted line has the same length.
    """
    widths = [len(h) for h in headers]
    cells: list[list[str]] = []
    for row in rows:
        line: list[str] = []
        for index, cell in enumerate(row):
            value = str(cell)
            if limits and index in limits:
                value = _truncate(value, *limits[index])
            line.append(value)
            widths[index] = max(widths[index], len(value))
        cells.append(line)
    lines = [
        " | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip()
    ]
    for line in cells:
        lines.append(
            " | ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip()
        )
    return lines


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factory",
        description="VoxStack model factory (offline CLI)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list catalog models")
    p_list.add_argument("--role", choices=["stt", "tts", "llm"], default=None)
    p_list.add_argument("--compatible-only", action="store_true")

    p_get = sub.add_parser("get", help="show one catalog entry")
    p_get.add_argument("id", help="canonical model id")

    p_plan = sub.add_parser(
        "plan", help="validate a selection and print ordered actions"
    )
    p_plan.add_argument("--stt", default=DEFAULT_STT_ID)
    p_plan.add_argument("--tts", default=DEFAULT_TTS_ID)
    p_plan.add_argument("--llm", default=DEFAULT_LLM_MODEL)
    p_plan.add_argument("--stt-device", choices=["auto", "cpu", "cuda"], default="auto")
    p_plan.add_argument("--tts-device", choices=["auto", "cpu", "cuda"], default="auto")
    p_plan.add_argument(
        "--dry-run",
        action="store_true",
        help="accepted no-op: plan never touches backends",
    )
    p_plan.add_argument(
        "--apply",
        action="store_true",
        help="apply via the in-memory FakeBackend (offline)",
    )

    p_svc = sub.add_parser(
        "services", help="inspect service descriptors (offline, no docker)"
    )
    svc_sub = p_svc.add_subparsers(dest="services_command", required=True)
    svc_sub.add_parser("list", help="list one descriptor per family")
    p_status = svc_sub.add_parser("status", help="show ports/URLs for one family")
    p_status.add_argument("family")
    p_logs = svc_sub.add_parser("logs", help="show recent logs (offline fake backend)")
    p_logs.add_argument("family")
    p_logs.add_argument("--tail", type=int, default=100)

    p_active = sub.add_parser(
        "active", help="print the merged live selection (defaults offline)"
    )
    p_active.add_argument("--desired-path", default=None)

    p_ports = sub.add_parser(
        "ports", help="show effective engine ports (canonical + env overrides)"
    )
    p_ports.add_argument("--family", default=None, help="single serving family")

    p_up = sub.add_parser(
        "up", help="write a compose override for a selection (offline)"
    )
    p_up.add_argument("--stt", default=DEFAULT_STT_ID)
    p_up.add_argument("--tts", default=DEFAULT_TTS_ID)
    p_up.add_argument("--llm", default=DEFAULT_LLM_MODEL)
    p_up.add_argument("--stt-device", choices=["auto", "cpu", "cuda"], default="auto")
    p_up.add_argument("--tts-device", choices=["auto", "cpu", "cuda"], default="auto")
    p_up.add_argument("--out", default="compose.factory.yaml")
    p_up.add_argument(
        "--dry-run",
        action="store_true",
        help="print YAML to stdout instead of writing a file",
    )
    p_tui = sub.add_parser(
        "tui", help="interactive service console (needs a terminal)"
    )
    p_tui.add_argument("--state-path", default=None,
                       help="desired-state JSON path")
    p_tui.add_argument("--refresh", type=float, default=5.0,
                       help="snapshot refresh seconds")
    return parser


def _cmd_list(args: argparse.Namespace) -> int:
    from .catalog import list_models

    models = list_models(args.role)
    if args.compatible_only:
        models = [m for m in models if m.gateway_compatible]
    rows = [
        [spec.id, spec.role, spec.runtime, spec.params, spec.license]
        for spec in models
    ]
    for line in _format_table(
        ["MODEL", "ROLE", "RUNTIME", "PARAMS", "LICENSE"],
        rows,
        limits={0: (ID_MAX_WIDTH, "middle"), 4: (LICENSE_MAX_WIDTH, "end")},
    ):
        print(line)
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    from .catalog import get_model

    spec = get_model(args.id)
    if spec is None:
        print(f"error: unknown model {args.id!r}", file=sys.stderr)
        return 2
    serving = spec.serving
    print(f"id: {spec.id}")
    print(f"role: {spec.role}")
    print(f"runtime: {spec.runtime}")
    print(f"family: {spec.family}")
    print(f"params: {spec.params}")
    print(f"size_gb: {spec.size_gb}")
    print(f"license: {spec.license}")
    print(f"languages: {', '.join(spec.languages)}")
    print(f"voices: {', '.join(spec.voices)}")
    print(f"streaming: {spec.streaming}")
    print(f"gateway_compatible: {spec.gateway_compatible}")
    if serving is not None:
        print(f"image: {serving.image}")
        print(f"host_port: {serving.host_port}")
        print(f"container_port: {serving.container_port}")
        print(f"gpu_class: {serving.gpu_class}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from .controller import FakeBackend, Selection, apply_selection

    sel = Selection(
        stt_id=args.stt,
        tts_id=args.tts,
        llm_model=args.llm,
        stt_device=args.stt_device,
        tts_device=args.tts_device,
    )
    if args.apply and not args.dry_run:
        out = apply_selection(sel, backend=FakeBackend(), dry_run=False)
    else:
        out = apply_selection(sel, dry_run=True)
    if "errors" in out:
        errors = out["errors"]
        print(f"error: invalid selection ({len(errors)} problem(s))", file=sys.stderr)
        for item in errors:
            print(f"{item.get('code')}: {item.get('message')}", file=sys.stderr)
        return 2
    actions = out["actions"]
    if not actions:
        print("no actions (empty selection)")
        return 0
    for action in actions:
        print(f"{action.kind} {json.dumps(action.detail, sort_keys=True)}")
    if "results" in out:
        print(f"applied {len(out['results'])} actions (FakeBackend)")
    return 0


def _cmd_services(args: argparse.Namespace) -> int:
    from .services.descriptor import describe_family, list_services
    from .services.manager import FakeServiceManager

    if args.services_command == "list":
        rows = [
            [
                desc.family,
                desc.image,
                f"{desc.host_port}->{desc.container_port}",
                desc.gpu_class,
                desc.health_url or "",
            ]
            for desc in list_services()
        ]
        for line in _format_table(
            ["FAMILY", "IMAGE", "PORTS", "GPU", "HEALTH"],
            rows,
            limits={1: (IMAGE_MAX_WIDTH, "end")},
        ):
            print(line)
        return 0
    if args.services_command == "status":
        desc = describe_family(args.family)
        if desc is None:
            print(f"error: unknown family {args.family!r}", file=sys.stderr)
            return 2
        print(f"family: {desc.family}")
        print(f"image: {desc.image}")
        print(f"host_port: {desc.host_port}")
        print(f"container_port: {desc.container_port}")
        print(f"gpu_class: {desc.gpu_class}")
        print(f"concurrency: {desc.concurrency}")
        print(f"health_url: {desc.health_url}")
        print(f"ready_url: {desc.ready_url}")
        print(f"models_url: {desc.models_url}")
        return 0
    if args.services_command == "logs":
        if describe_family(args.family) is None:
            print(f"error: unknown family {args.family!r}", file=sys.stderr)
            return 2
        tail = args.tail if isinstance(args.tail, int) and args.tail > 0 else 100
        print(FakeServiceManager().logs(args.family, tail=tail))
        return 0
    print(f"error: unknown services command {args.services_command!r}", file=sys.stderr)
    return 2


def _cmd_active(args: argparse.Namespace) -> int:
    from .active import active

    sel = active(desired_path=args.desired_path)
    print(f"stt_id: {sel['stt_id']}")
    print(f"tts_id: {sel['tts_id']}")
    print(f"llm_model: {sel['llm_model']}")
    return 0


def _cmd_ports(args: argparse.Namespace) -> int:
    from . import ports as _ports
    from .services.descriptor import describe_family, list_services

    if args.family:
        desc = describe_family(args.family)
        if desc is None:
            print(f"error: unknown family {args.family!r}", file=sys.stderr)
            return 2
        pairs = [(args.family, desc)]
    else:
        pairs = [(d.family, d) for d in list_services()]
    rows: list[list[str]] = []
    remapped = False
    for fam, desc in pairs:
        if desc is None:  # pragma: no cover - defensive; list_services never yields None
            continue
        canon = _ports.canonical_host_port(fam)
        host = str(desc.host_port)
        if desc.host_port != canon:
            host += "*"
            remapped = True
        rows.append([fam, host, str(desc.container_port), _ports.env_name(fam)])
    for line in _format_table(["FAMILY", "HOST", "CONTAINER", "ENV"], rows):
        print(line)
    if remapped:
        print("* host port remapped from canonical via the ENV variable shown")
    return 0


def _cmd_up(args: argparse.Namespace) -> int:
    from .compose import build_override, dump_compose_yaml, write_override
    from .controller import Selection, validate

    try:
        stt = getattr(args, "stt", DEFAULT_STT_ID)
        tts = getattr(args, "tts", DEFAULT_TTS_ID)
        stt_id = stt if isinstance(stt, str) and stt else None
        tts_id = tts if isinstance(tts, str) and tts else None
        if isinstance(stt_id, str) and not stt_id.strip():
            stt_id = None
        if isinstance(tts_id, str) and not tts_id.strip():
            tts_id = None
        sel = Selection(
            stt_id=stt_id,
            tts_id=tts_id,
            llm_model=getattr(args, "llm", DEFAULT_LLM_MODEL),
            stt_device=getattr(args, "stt_device", "auto"),
            tts_device=getattr(args, "tts_device", "auto"),
        )
        errors = validate(sel)
        if errors:
            print(
                f"error: invalid selection ({len(errors)} problem(s))",
                file=sys.stderr,
            )
            for item in errors:
                print(f"{item.get('code')}: {item.get('message')}", file=sys.stderr)
            return 2
        compose = build_override(sel)
        text = dump_compose_yaml(compose)
        if getattr(args, "dry_run", False):
            sys.stdout.write(text if text.endswith("\n") else text + "\n")
            return 0
        out = write_override(getattr(args, "out", "compose.factory.yaml"), sel)
        print(out)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _cmd_tui(args: argparse.Namespace) -> int:
    """Launch the interactive console (lazy import: no curses at CLI load)."""
    from factory.tui.app import main as tui_main

    argv = []
    if getattr(args, "state_path", None):
        argv += ["--state-path", str(args.state_path)]
    if getattr(args, "refresh", None) is not None:
        argv += ["--refresh", str(args.refresh)]
    return int(tui_main(argv))


def main(argv: list[str] | None = None) -> int:
    """Run the factory CLI; never raises (errors return 2)."""
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 2
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        if args.command == "list":
            return _cmd_list(args)
        if args.command == "get":
            return _cmd_get(args)
        if args.command == "plan":
            return _cmd_plan(args)
        if args.command == "services":
            return _cmd_services(args)
        if args.command == "active":
            return _cmd_active(args)
        if args.command == "ports":
            return _cmd_ports(args)
        if args.command == "up":
            return _cmd_up(args)
        if args.command == "tui":
            return _cmd_tui(args)
        print(f"error: unknown command {args.command!r}", file=sys.stderr)  # pragma: no cover - defensive; argparse restricts choices
        return 2  # pragma: no cover - defensive; argparse restricts choices
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


__all__ = ["main"]
