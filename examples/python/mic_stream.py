#!/usr/bin/env python3
"""Stream microphone audio to the VoxStack gateway.

Install the optional client dependencies:

    pip install sounddevice websockets

Then run:

    python examples/python/mic_stream.py --url ws://localhost:8100

The script captures 16 kHz mono PCM16 audio and sends it as binary frames to
``/v1/stream``.  Partials are printed as they arrive; Ctrl+C finishes the
utterance and prints the final transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import sys

import sounddevice as sd
from websockets.asyncio.client import connect

SAMPLE_RATE = 16_000
BLOCK_SAMPLES = 1_600  # 100 ms


def build_url(base: str, model: str) -> str:
    base = base.rstrip("/")
    if base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    elif base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    return f"{base}/v1/stream?model={model}"


async def run(args: argparse.Namespace) -> int:
    loop = asyncio.get_running_loop()
    audio: asyncio.Queue[bytes] = asyncio.Queue()
    stop = asyncio.Event()

    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # pragma: no cover - Windows
            loop.add_signal_handler(signum, stop.set)

    protocols = (
        [f"openai-insecure-api-key.{args.api_key}"] if args.api_key else None
    )

    async with connect(
        build_url(args.url, args.model),
        subprotocols=protocols,
        max_size=2**22,
        ping_interval=20,
    ) as websocket:
        created = json.loads(await websocket.recv())
        if created.get("type") != "session.created":
            print(f"Unexpected handshake: {created}", file=sys.stderr)
            return 1

        print(
            f"Connected. model={created.get('model')} "
            f"sample_rate={created.get('sample_rate')} "
            f"max_audio_seconds={created.get('max_audio_seconds')}"
        )
        print("Listening... press Ctrl+C to stop and finalise.\n")

        def callback(indata, frames, time_info, status) -> None:
            if status:
                print(status, file=sys.stderr)
            loop.call_soon_threadsafe(audio.put_nowait, bytes(indata))

        finished = asyncio.Event()
        partial = ""

        async def send_audio() -> None:
            stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=BLOCK_SAMPLES,
                callback=callback,
            )
            with stream:
                while not stop.is_set():
                    try:
                        chunk = await asyncio.wait_for(audio.get(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
                    await websocket.send(chunk)
            await websocket.send(
                json.dumps({"type": "input_audio_buffer.commit", "final": True})
            )

        async def receive_events() -> None:
            nonlocal partial
            async for raw in websocket:
                event = json.loads(raw)
                event_type = event.get("type")
                if event_type == "transcription.delta":
                    partial += event.get("delta", "")
                    print(partial, end="\r", flush=True)
                elif event_type == "transcription.done":
                    text = event.get("text", partial)
                    print(f"\rFinal: {text}\n")
                    finished.set()
                    return
                elif event_type == "error":
                    print(f"\nError: {event.get('error')}", file=sys.stderr)
                    finished.set()
                    return

        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(receive_events())
        try:
            await finished.wait()
        finally:
            for task in (sender, receiver):
                task.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="ws://localhost:8100",
        help="Gateway base URL (ws:// or http://)",
    )
    parser.add_argument(
        "--model",
        default="mistralai/Voxtral-Mini-4B-Realtime-2602",
    )
    parser.add_argument("--api-key", default=None, help="SERVICE_API_KEY, if set")
    parser.add_argument(
        "--device",
        default=None,
        help="Optional sounddevice input device name or index",
    )
    args = parser.parse_args()

    if args.device is not None:
        device = args.device
        with contextlib.suppress(ValueError):
            device = int(device)
        sd.default.device = (device, None)

    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
