"""Runs inside the acceptance agent container: local Responses stub + WS probe."""

import json
import queue
import sys
import threading
import time
from urllib.parse import urlencode

import httpx
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import ServerConnection, serve

transcripts: queue.Queue[str] = queue.Queue()


def responses_stub(ws: ServerConnection) -> None:
    assert ws.request.path == "/v1/responses"
    assert ws.request.headers["Authorization"] == "Bearer local-test-only"
    for raw in ws:
        request = json.loads(raw)
        assert request["type"] == "response.create"
        lane = request["stream_id"]
        parts = []
        for message in request["input"]:
            if message.get("role") != "user":
                continue
            content = message.get("content", [])
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.extend(part.get("text", "") for part in content if isinstance(part, dict))
        user_text = " ".join(parts).strip()

        # VAD can split the greeting fixture into two segments. Emit audio
        # only for the target utterance, never for the startup greeting.
        if "ready" in user_text.lower():
            transcripts.put(user_text)
            ws.send(json.dumps({"type": "response.output_text.delta", "stream_id": lane,
                                "delta": "Your table is ready."}))
        ws.send(json.dumps({"type": "response.completed", "stream_id": lane,
                            "response": {"model": "gpt-4o", "output": []}}))


def main() -> None:
    pcm = b"\x00" * 6400 + sys.stdin.buffer.read() + b"\x00" * 64000
    options = httpx.get("http://127.0.0.1:8103/v1/speech-options", timeout=10).raise_for_status().json()
    assert options["voice_cloning"] is False
    assert [row["id"] for row in options["stt"]] == ["qwen3-asr"]
    assert [row["id"] for row in options["tts"]] == ["libra-tts"]
    base = "ws://127.0.0.1:8103/ws?"
    with connect(base + urlencode({"stt_engine": "qwen3-asr", "stt_model": "stale"}), open_timeout=10) as ws:
        try:
            ws.recv(timeout=5)
        except ConnectionClosed as exc:
            assert exc.rcvd and exc.rcvd.code == 1008 and "no longer matches" in exc.rcvd.reason
        else:
            raise AssertionError("Stale session model was not rejected")
    params = {"session": "cpu-e2e", "stt_engine": "qwen3-asr", "tts_engine": "libra-tts",
              "stt_model": options["stt"][0]["model"], "tts_model": options["tts"][0]["model"],
              "tts_language": "en", "voice": "nina"}
    with serve(responses_stub, "127.0.0.1", 8199) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        with connect(base + urlencode(params), open_timeout=10) as ws:
            for offset in range(0, len(pcm), 640):
                ws.send(pcm[offset:offset + 640])
                time.sleep(0.02)
            deadline = time.monotonic() + 45
            while True:
                try:
                    frame = ws.recv(timeout=max(0, deadline - time.monotonic()))
                except TimeoutError as exc:
                    where = "after reaching the LLM stub" if not transcripts.empty() else "before reaching the LLM stub"
                    raise AssertionError(f"Pipecat turn timed out {where}") from exc
                if isinstance(frame, bytes) and len(frame) % 2 == 0 and any(frame):
                    break
            text = transcripts.get_nowait()
            assert "ready" in text.lower(), text
            print(f"Pipecat turn passed: {text!r} -> local Responses stub -> non-silent PCM")


if __name__ == "__main__":
    main()
