"""Voice catalogue for the two interpreter characters (edge-tts neural voices)."""

from typing import Literal

Language = Literal["ko", "id", "en"]
Character = Literal["male", "female"]

LANGUAGE_NAMES: dict[str, str] = {
    "ko": "Korean",
    "id": "Indonesian",
    "en": "English",
}

# Calm, trustworthy voices that suit a professional interpreter.
VOICES: dict[str, dict[str, str]] = {
    "male": {
        "ko": "ko-KR-InJoonNeural",
        "id": "id-ID-ArdiNeural",
        "en": "en-US-ChristopherNeural",
    },
    "female": {
        "ko": "ko-KR-SunHiNeural",
        "id": "id-ID-GadisNeural",
        "en": "en-US-AriaNeural",
    },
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
