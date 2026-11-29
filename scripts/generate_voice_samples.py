"""Generate sample voice clips for both interpreter characters with edge-tts.

Usage:
    python scripts/generate_voice_samples.py

Writes assets/samples/{male,female}_{ko,id,en}.mp3.
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.tts import communicate  # noqa: E402

OUT_DIR = ROOT / "assets" / "samples"

SAMPLES = {
    "male": {
        "ko": "안녕하십니까. 오늘 회의의 순차통역을 맡은 통역사입니다. 발언을 마치시면 바로 통역해 드리겠습니다.",
        "id": "Selamat pagi, Bapak dan Ibu. Saya penerjemah konsekutif untuk rapat hari ini. Silakan berbicara, dan saya akan segera menerjemahkannya.",
        "en": "Good morning, everyone. I will be your consecutive interpreter for today's meeting. Please go ahead, and I will interpret right after you finish.",
    },
    "female": {
        "ko": "안녕하세요. 오늘 행사의 통역을 담당하게 된 통역사입니다. 정확하고 원활한 소통을 도와드리겠습니다.",
        "id": "Halo, selamat datang. Saya penerjemah untuk acara hari ini. Saya akan membantu komunikasi berjalan dengan lancar dan akurat.",
        "en": "Hello and welcome. I am the interpreter for today's event. I will help make sure our communication is clear and accurate.",
    },
}


async def generate(character: str, language: str, text: str) -> Path:
    out = OUT_DIR / f"{character}_{language}.mp3"
    await communicate(text, character, language).save(str(out))
    return out


async def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for character, texts in SAMPLES.items():
        for language, text in texts.items():
            try:
                path = await generate(character, language, text)
                print(f"Saved {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
            except Exception as exc:
                print(f"Failed {character}_{language}: {exc}", file=sys.stderr)
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
