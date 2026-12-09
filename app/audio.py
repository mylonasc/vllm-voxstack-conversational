"""Audio ingestion helpers for the batch transcription endpoint."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from fastapi import UploadFile

from .config import Settings

RAW_PCM_CONTENT_TYPES = {
    "audio/pcm",
    "audio/x-pcm",
    "audio/l16",
}
RAW_PCM_SUFFIXES = {".pcm", ".raw", ".s16le", ".pcm16"}


class AudioConversionError(RuntimeError):
    """Raised when an uploaded file cannot be decoded or is too large."""


def is_raw_pcm(filename: str | None, content_type: str | None) -> bool:
    """Decide whether an upload is headerless PCM16 rather than a container.

    ``application/octet-stream`` is deliberately ambiguous: many clients use it
    for every binary upload, including WAV and MP3 files.  For that content type
    only the filename suffix can opt into raw PCM.
    """

    media_type = (content_type or "").split(";")[0].strip().lower()
    suffix = Path(filename or "").suffix.lower()

    return media_type in RAW_PCM_CONTENT_TYPES or suffix in RAW_PCM_SUFFIXES


def ffmpeg_available(settings: Settings) -> bool:
    return shutil.which(settings.ffmpeg_bin) is not None


async def save_upload(upload: UploadFile, destination: Path, *, max_bytes: int) -> int:
    """Copy an upload to disk while enforcing a size limit."""

    total = 0
    with destination.open("wb") as output:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise AudioConversionError(
                    f"Upload exceeds the {max_bytes // (1024 * 1024)} MiB limit"
                )
            output.write(chunk)
    if total == 0:
        raise AudioConversionError("Uploaded file is empty")
    return total


async def convert_to_pcm16(input_path: Path, output_path: Path, settings: Settings) -> None:
    """Decode any ffmpeg-supported file to mono PCM16 at the service sample rate."""

    if not ffmpeg_available(settings):
        raise AudioConversionError(
            "ffmpeg is not installed. Install ffmpeg or upload raw PCM16 audio with "
            "the audio/pcm content type."
        )

    process = await asyncio.create_subprocess_exec(
        settings.ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(settings.sample_rate),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        str(output_path),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await process.communicate()
    if process.returncode != 0:
        message = stderr.decode("utf-8", "replace").strip()
        raise AudioConversionError(f"ffmpeg could not decode the upload: {message}")
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise AudioConversionError("ffmpeg produced no audio; does the file contain an audio track?")
