"""Text-to-speech with edge-tts."""

import os

import edge_tts

from .voices import voice_for


def _proxy() -> str | None:
    # edge-tts (aiohttp) ignores proxy environment variables, so pass it explicitly.
    return os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None


def communicate(text: str, character: str, language: str) -> edge_tts.Communicate:
    return edge_tts.Communicate(text, voice_for(character, language), proxy=_proxy())


async def synthesize(text: str, character: str, language: str) -> bytes:
    """Return MP3 audio for ``text`` in the character's voice for ``language``."""
    audio = bytearray()
    async for chunk in communicate(text, character, language).stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    if not audio:
        raise RuntimeError("edge-tts returned no audio")
    return bytes(audio)
