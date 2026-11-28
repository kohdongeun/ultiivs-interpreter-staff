"""Voice catalogue for the two interpreter characters (edge-tts neural voices)."""

from dataclasses import dataclass
from typing import Literal

Language = Literal["ko", "id", "en"]
Character = Literal["male", "female"]

LANGUAGE_NAMES: dict[str, str] = {
    "ko": "Korean",
    "id": "Indonesian",
    "en": "English",
}


@dataclass(frozen=True)
class Prosody:
    """edge-tts prosody settings (rate/volume as +/-N%, pitch as +/-NHz)."""

    rate: str = "+0%"
    volume: str = "+0%"
    pitch: str = "+0Hz"


VOICES: dict[str, dict[str, str]] = {
    "male": {
        "ko": "ko-KR-InJoonNeural",
        "id": "id-ID-ArdiNeural",
        "en": "en-US-AndrewNeural",
    },
    "female": {
        "ko": "ko-KR-SunHiNeural",
        "id": "id-ID-GadisNeural",
        "en": "en-US-AvaNeural",
    },
}

PROSODY: dict[str, Prosody] = {
    # Trustworthy, deeper business tone: slightly slower and lower.
    "male": Prosody(rate="-5%", pitch="-2Hz"),
    # Clear, precise announcer tone: a touch slower for articulation, slightly louder.
    "female": Prosody(rate="-3%", volume="+5%"),
}

CHARACTERS: dict[str, dict[str, str]] = {
    "male": {
        "name": "Male interpreter",
        "avatar": "assets/avatars/male_interpreter.png",
    },
    "female": {
        "name": "Female interpreter",
        "avatar": "assets/avatars/female_interpreter.png",
    },
}


def voice_for(character: str, language: str) -> str:
    return VOICES[character][language]


def prosody_for(character: str) -> Prosody:
    return PROSODY[character]
