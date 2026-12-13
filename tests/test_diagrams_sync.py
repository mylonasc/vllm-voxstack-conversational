"""Diagrams are single-sourced (DOC-04).

Editable copies live only in ``docs/*.svg``. The site serves them through
symlinks in ``website/static/img/``, so a rebuild picks up edits with no
manual copying — and this test fails if anyone replaces a symlink with a
separate copy that can silently drift (as ``architecture.svg`` once did).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DIAGRAMS = [
    "architecture",
    "architecture-engines",
    "architecture-factory",
    "architecture-runtime",
]


def test_site_diagrams_are_symlinks_into_docs() -> None:
    for name in DIAGRAMS:
        link = ROOT / "website" / "static" / "img" / f"{name}.svg"
        assert link.is_symlink(), f"{link}: must be a symlink into docs/"
        target = (link.parent / link.readlink()).resolve()
        expected = (ROOT / "docs" / f"{name}.svg").resolve()
        assert target == expected, f"{link}: resolves to {target}, want {expected}"


def test_canonical_diagrams_exist_and_render() -> None:
    for name in DIAGRAMS:
        source = ROOT / "docs" / f"{name}.svg"
        assert source.is_file(), f"docs/{name}.svg: canonical copy missing"
        text = source.read_text(encoding="utf-8")
        assert "<svg" in text and "</svg>" in text, f"docs/{name}.svg: not SVG"
        # Served through the symlink, so the site sees the same bytes.
        served = ROOT / "website" / "static" / "img" / f"{name}.svg"
        assert served.read_text(encoding="utf-8") == text
