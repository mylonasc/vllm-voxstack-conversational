"""Minimal audio helpers for adapters (stdlib only).

The gateway core has its own ffmpeg-based conversion; adapters carry a tiny
self-contained decoder so they stay usable from spike harnesses and tests
without extra dependencies.  Only what backends need is here: WAV container
parsing (PCM 8/16/24/32-bit and IEEE float, any rate/channels) and mono
resampling to the 16 kHz convention.
"""

from __future__ import annotations

import io
import struct


def wav_to_pcm16(payload: bytes) -> tuple[bytes, int, int]:
    """Decode a WAV payload to ``(pcm16 mono bytes, sample rate, channels)``."""
    if payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt_tag = 1
    channels = 1
    rate = 16000
    width = 2
    data = b""
    pos = 12
    while pos + 8 <= len(payload):
        chunk_id = payload[pos : pos + 4]
        (chunk_size,) = struct.unpack("<I", payload[pos + 4 : pos + 8])
        body = payload[pos + 8 : pos + 8 + chunk_size]
        if chunk_id == b"fmt ":
            (fmt_tag, channels, rate, _, _, bits) = struct.unpack("<HHIIHH", body[:16])
            width = bits // 8
        elif chunk_id == b"data":
            data = body
            break
        pos += 8 + chunk_size + (chunk_size & 1)
    if not data:
        raise ValueError("WAV has no data chunk")

    if fmt_tag == 3 and width == 4:
        count = len(data) // 4
        frames = [
            max(-1.0, min(1.0, v))
            for v in struct.unpack(f"<{count}f", data[: count * 4])
        ]
    elif fmt_tag == 1:
        if width == 1:
            frames = [(b - 128) / 128.0 for b in data]
        elif width == 2:
            count = len(data) // 2
            frames = [
                v / 32768.0 for v in struct.unpack(f"<{count}h", data[: count * 2])
            ]
        elif width == 3:
            frames = []
            for i in range(0, len(data) - 2, 3):
                raw = data[i] | (data[i + 1] << 8) | (data[i + 2] << 16)
                if raw & 0x800000:
                    raw -= 0x1000000
                frames.append(raw / 8388608.0)
        elif width == 4:
            count = len(data) // 4
            frames = [
                v / 2147483648.0 for v in struct.unpack(f"<{count}i", data[: count * 4])
            ]
        else:
            raise ValueError(f"unsupported PCM width {width}")
    else:
        raise ValueError(f"unsupported WAV format tag {fmt_tag} width {width}")

    if channels > 1:
        frames = [
            sum(frames[i * channels : (i + 1) * channels]) / channels
            for i in range(len(frames) // channels)
        ]
    pcm16 = struct.pack(
        f"<{len(frames)}h",
        *(max(-32768, min(32767, int(round(s * 32767)))) for s in frames),
    )
    return pcm16, rate, 1


def resample_mono(pcm16: bytes, rate: int, target: int = 16000) -> bytes:
    """Resample PCM16 mono bytes from ``rate`` to ``target`` (linear)."""
    if rate == target or not pcm16:
        return pcm16
    count = len(pcm16) // 2
    samples = [v / 32768.0 for v in struct.unpack(f"<{count}h", pcm16)]
    ratio = target / rate
    out = [0.0] * int(len(samples) * ratio)
    for i in range(len(out)):
        position = i / ratio
        lo = int(position)
        frac = position - lo
        hi = min(lo + 1, len(samples) - 1)
        out[i] = samples[lo] * (1 - frac) + samples[hi] * frac
    return struct.pack(
        f"<{len(out)}h",
        *(max(-32768, min(32767, int(round(s * 32767)))) for s in out),
    )


def parse_wav_header(payload: bytes) -> tuple[int, int, int] | None:
    """Return ``(sample_rate, channels, data_offset)`` for a WAV header."""
    if len(payload) < 12 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        return None
    pos = 12
    channels = 1
    rate = 16000
    while pos + 8 <= len(payload):
        chunk_id = payload[pos : pos + 4]
        (chunk_size,) = struct.unpack("<I", payload[pos + 4 : pos + 8])
        body = pos + 8
        if chunk_id == b"fmt ":
            if body + 16 > len(payload):
                return None
            _, channels, rate, _, _, _ = struct.unpack(
                "<HHIIHH", payload[body : body + 16]
            )
        elif chunk_id == b"data":
            return (rate, channels, body)
        pos = body + chunk_size + (chunk_size & 1)
    return None


def sine_wav(seconds: float, *, rate: int = 16000, freq: float = 440.0) -> bytes:
    """Generate a mono float WAV tone; test/fixture helper, not for serving."""
    import math

    frames = [
        math.sin(2 * math.pi * freq * i / rate) * 0.5
        for i in range(int(seconds * rate))
    ]
    raw = struct.pack(f"<{len(frames)}f", *frames)
    out = io.BytesIO()
    out.write(b"RIFF")
    out.write(struct.pack("<I", 36 + len(raw)))
    out.write(b"WAVEfmt ")
    out.write(struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32))
    out.write(b"data")
    out.write(struct.pack("<I", len(raw)))
    out.write(raw)
    return out.getvalue()
