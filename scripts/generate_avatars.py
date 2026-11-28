"""Generate interpreter avatar images with the OpenAI Images API.

Usage:
    OPENAI_API_KEY=... python scripts/generate_avatars.py [name ...]

Images are written to assets/avatars/. Pass one or more avatar names
(e.g. male_interpreter) to regenerate only those.
"""

import base64
import os
import sys
from pathlib import Path

import requests

API_URL = "https://api.openai.com/v1/images/generations"
MODEL = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-1")
SIZE = "1024x1536"  # portrait, highest portrait resolution for gpt-image-1
QUALITY = "high"

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "avatars"

COMMON = (
    "Photorealistic professional studio headshot portrait, upper body, facing the camera "
    "directly, centered composition. Softly blurred modern office background with gentle "
    "bokeh. Soft, even studio key light with subtle rim light, natural skin texture, "
    "sharp focus on the eyes, shot on a full-frame camera with an 85mm lens at f/2.0. "
    "Natural, realistic anatomy and facial proportions. No text, no logos, no watermark."
)

AVATARS = {
    "male_interpreter": (
        "A trustworthy and courteous Korean businessman in his late 30s who works as a "
        "professional interpreter. He wears a dark navy suit, a crisp white dress shirt "
        "and a neat, tidy tie. Well-groomed, neat short hairstyle. A gentle, warm and "
        "professional smile. " + COMMON
    ),
    "female_interpreter": (
        "An intelligent, polished Korean woman in her early 30s who works as a "
        "professional interpreter, with the refined look of a news anchor. She wears a "
        "neat ivory blouse under a navy business jacket. Neatly styled, well-kept hair. "
        "A clear, confident and trustworthy expression with a subtle smile. " + COMMON
    ),
}


def generate(name: str, prompt: str, api_key: str) -> Path:
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": MODEL,
            "prompt": prompt,
            "size": SIZE,
            "quality": QUALITY,
            "n": 1,
        },
        timeout=300,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"{name}: HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()["data"][0]
    if "b64_json" in data:
        image_bytes = base64.b64decode(data["b64_json"])
    else:
        image_bytes = requests.get(data["url"], timeout=120).content
    out = OUT_DIR / f"{name}.png"
    out.write_bytes(image_bytes)
    return out


def main() -> int:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 1
    names = sys.argv[1:] or list(AVATARS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for name in names:
        if name not in AVATARS:
            print(f"Unknown avatar: {name}", file=sys.stderr)
            failed = True
            continue
        try:
            path = generate(name, AVATARS[name], api_key)
            print(f"Saved {path}")
        except Exception as exc:  # report and continue with the next image
            print(f"Failed: {exc}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
