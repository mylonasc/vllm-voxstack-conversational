"""VoxStack voice agent: Pipecat pipeline over the local STT/TTS engines.

Each browser WebSocket connection runs one pipeline::

    microphone -> VoxStack STT -> OpenAI gpt-4o -> VoxStack TTS -> speaker

Audio stays on the LAN (both engines are local); only the LLM call goes to
OpenAI. See README section "Voice agent (Pipecat)".
"""

__version__ = "0.1.0"
