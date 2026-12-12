"""STT warmup payloads must be server-parseable audio.

Regression test for 3x `warm-failed` outages (granite / qwen3-asr /
nemotron): warm() sent a raw dummy (``b"\\x00\\x01" * N``) that fails RIFF
parsing, so /ready stayed warm-failed forever. faster-whisper is the
exception that proves the rule — its ``_as_wav`` wraps raw PCM into a WAV,
so its raw warm payload is valid *through* that helper.

Heavy model imports live inside ``main()``, so importing these server
modules is cheap (stdlib + harness only at module scope).
"""

from __future__ import annotations

import importlib.util
import io
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_server(family: str):
    path = ROOT / "engines" / family / "server.py"
    assert path.exists(), f"engines/{family}: no server.py"
    spec = importlib.util.spec_from_file_location(f"{family}_server", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_valid_wav(payload: bytes, *, family: str) -> None:
    assert payload[:4] == b"RIFF", f"{family}: warm payload is not a WAV (no RIFF)"
    with wave.open(io.BytesIO(payload), "rb") as wav:
        assert wav.getnchannels() == 1, f"{family}: warm WAV must be mono"
        assert wav.getsampwidth() == 2, f"{family}: warm WAV must be 16-bit"
        assert wav.getframerate() == 16000, f"{family}: warm WAV must be 16 kHz"
        frames = wav.getnframes()
        assert frames >= 8000, f"{family}: warm WAV too short ({frames} frames)"


def test_silent_wav_helpers_produce_valid_wav() -> None:
    """Every _silent_wav() helper must emit a parseable mono 16 kHz WAV."""
    found = []
    for server in sorted((ROOT / "engines").glob("*/server.py")):
        family = server.parent.name
        try:
            module = _load_server(family)
        except Exception:
            continue  # cohere-style images without importable helpers
        fn = getattr(module, "_silent_wav", None)
        if fn is None:
            continue
        found.append(family)
        _assert_valid_wav(fn(), family=family)
    assert found, "no _silent_wav helpers found — test is vacuous"


def test_faster_whisper_raw_warm_is_wrapped_to_wav() -> None:
    """faster-whisper warms with raw PCM, valid only via _as_wav()."""
    module = _load_server("faster-whisper")
    assert hasattr(module, "_as_wav"), "faster-whisper must keep _as_wav"
    raw = b"\x00\x01" * 8000
    wrapped = module._as_wav(raw)
    _assert_valid_wav(wrapped, family="faster-whisper")
    # Already-WAV input must pass through untouched.
    assert module._as_wav(wrapped) == wrapped


def test_no_raw_dummy_warm_without_wav_wrapper() -> None:
    """Static guard: raw b"\\x00\\x01" warm payloads require _as_wav."""
    offenders = []
    for server in sorted((ROOT / "engines").glob("*/server.py")):
        text = server.read_text()
        if "def warm" not in text:
            continue
        if '_silent_wav()' in text:
            continue  # valid-WAV path, covered functionally above
        if 'b"\\x00' in text or "b'\\x00" in text:
            if "_as_wav" not in text:
                offenders.append(server.parent.name)
    assert not offenders, (
        f"raw-dummy warm without WAV wrapper (would warm-fail): {offenders}"
    )
