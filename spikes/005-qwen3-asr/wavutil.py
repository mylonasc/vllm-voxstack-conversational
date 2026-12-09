#!/usr/bin/env python3
"""Minimal WAV reader/writer for the STT benchmark harness (stdlib only).

FLEURS distributes IEEE-float (format tag 3) WAVs, which :mod:`wave` cannot
parse, so this module parses the RIFF chunks directly.  Supported: PCM
8/16/24/32-bit and 32-bit float, any channel count/rate.
"""

from __future__ import annotations

import io
import struct


def read_wav(payload: bytes) -> tuple[list[float], int, int]:
    """Return (mono float32 samples in [-1, 1], sample rate, channels)."""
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

    frames: list[float] = []
    if fmt_tag == 3 and width == 4:  # IEEE float32
        count = len(data) // 4
        values = struct.unpack(f"<{count}f", data[: count * 4])
        frames = [max(-1.0, min(1.0, v)) for v in values]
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
    return frames, rate, channels


def write_wav_pcm16(samples: list[float], rate: int = 16000) -> bytes:
    """Encode mono float samples as a PCM16 WAV payload."""
    raw = struct.pack(
        f"<{len(samples)}h",
        *(max(-32768, min(32767, int(round(s * 32767)))) for s in samples),
    )
    out = io.BytesIO()
    out.write(b"RIFF")
    out.write(struct.pack("<I", 36 + len(raw)))
    out.write(b"WAVEfmt ")
    out.write(struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16))
    out.write(b"data")
    out.write(struct.pack("<I", len(raw)))
    out.write(raw)
    return out.getvalue()


def duration_seconds(payload: bytes) -> float:
    samples, rate, _ = read_wav(payload)
    return len(samples) / rate if rate else 0.0


def resample(samples: list[float], rate: int, target: int = 16000) -> list[float]:
    if rate == target or not samples:
        return samples
    ratio = target / rate
    new_len = int(len(samples) * ratio)
    out = [0.0] * new_len
    for i in range(new_len):
        position = i / ratio
        lo = int(position)
        frac = position - lo
        hi = min(lo + 1, len(samples) - 1)
        out[i] = samples[lo] * (1 - frac) + samples[hi] * frac
    return out


def join_wav(
    payloads: list[bytes], gap_seconds: float = 0.5, target_rate: int = 16000
) -> bytes:
    """Concatenate WAV payloads (any supported encoding) with silence gaps."""
    merged: list[float] = []
    for index, payload in enumerate(payloads):
        samples, rate, _ = read_wav(payload)
        samples = resample(samples, rate, target_rate)
        if index:
            merged.extend([0.0] * int(target_rate * gap_seconds))
        merged.extend(samples)
    return write_wav_pcm16(merged, target_rate)
