"""Engine catalog pages stay in sync with the port registry (DOC-03).

``engines/ports.py`` is the single source of truth for canonical ports.
Every catalog page must name its family's host port and serving image, so
a port or image change without a docs update fails here instead of
silently drifting (same pattern as ``tests/test_ports_registry.py``).
"""

from __future__ import annotations

from pathlib import Path

from engines.ports import ENGINE_FAMILIES, PORTS

ROOT = Path(__file__).resolve().parent.parent

# vLLM residents have catalog pages but no harness port key; their registry
# keys and images are pinned here next to the assertion.
RESIDENTS = {
    "voxtral": {"port_key": "vllm-stt", "image": "voxstack-vllm:local"},
    "qwen3-tts": {"port_key": "vllm-tts", "image": "voxstack-vllm:local"},
}

IMAGES = {
    "faster-whisper": "engines/faster-whisper",
    "pocket-tts": "engines/pocket-tts",
    "granite-turboctc": "engines/granite-turboctc",
    "qwen3-asr": "engines/qwen3-asr",
    "nemotron-streaming": "engines/nemotron-streaming",
    "kyutai-stt": "engines/kyutai-stt",
    "libra-tts": "engines/libra-tts",
    "cohere-transcribe": "vllm/vllm-openai:cohere-asr-v2",
}


def _page(family: str) -> str:
    path = ROOT / "website" / "docs" / "engines" / f"{family}.md"
    assert path.is_file(), f"website/docs/engines/{family}.md: catalog page missing"
    return path.read_text(encoding="utf-8")


def test_harness_engine_pages_name_canonical_ports_and_images() -> None:
    for family in ENGINE_FAMILIES:
        text = _page(family)
        host = PORTS[family]["host"]
        container = PORTS[family]["container"]
        assert str(host) in text, f"{family}: host port {host} missing from page"
        assert str(container) in text, (
            f"{family}: container port {container} missing from page"
        )
        assert IMAGES[family] in text, f"{family}: image missing from page"


def test_resident_engine_pages_name_ports_and_images() -> None:
    for family, pinned in RESIDENTS.items():
        text = _page(family)
        host = PORTS[pinned["port_key"]]["host"]
        assert str(host) in text, f"{family}: host port {host} missing from page"
        assert pinned["image"] in text, f"{family}: image missing from page"


def test_catalog_index_links_every_family() -> None:
    index = (ROOT / "website" / "docs" / "engines" / "index.md").read_text(
        encoding="utf-8"
    )
    for family in list(ENGINE_FAMILIES) + sorted(RESIDENTS):
        assert family in index, f"engines/index.md: {family} not linked"
