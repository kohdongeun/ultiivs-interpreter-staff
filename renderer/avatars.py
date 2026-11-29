"""Per-character avatar configuration.

Mouth coordinates are in pixels of the source avatar image and were measured
on assets/avatars/*.png. Regenerating an avatar means re-measuring them.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AvatarConfig:
    key: str
    display_name: str
    image: Path
    mouth_x: int  # centre of the mouth
    lip_y: int  # line where the upper and lower lips meet
    mouth_half_width: int  # half the width of the lips
    lip_curve: float  # lip line offset at the mouth corners (px, negative = corners higher)
    accent_bgr: tuple[int, int, int]


AVATARS: dict[str, AvatarConfig] = {
    "male": AvatarConfig(
        key="male",
        display_name="Male Interpreter",
        image=ROOT / "assets" / "avatars" / "male_interpreter.png",
        mouth_x=423,
        lip_y=427,
        mouth_half_width=44,
        lip_curve=-1.0,
        accent_bgr=(214, 160, 64),  # steel blue
    ),
    "female": AvatarConfig(
        key="female",
        display_name="Female Interpreter",
        image=ROOT / "assets" / "avatars" / "female_interpreter.png",
        mouth_x=394,
        lip_y=425,
        mouth_half_width=44,
        lip_curve=-5.0,
        accent_bgr=(170, 120, 230),  # soft rose
    ),
}

LANGUAGE_LABELS = {"ko": "한국어", "id": "Bahasa Indonesia", "en": "English"}
