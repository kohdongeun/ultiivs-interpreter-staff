"""Generate interpreter avatar images with Pollinations.ai (Flux model).

Pollinations is free and needs no API key: an image is fetched from a URL
that carries the prompt and the generation options.

Usage:
    python scripts/generate_avatars.py [name ...]

Images are written to assets/avatars/. Pass one or more avatar names
(e.g. male_interpreter) to regenerate only those. Set AVATAR_SEED to try
a different variation.
"""

import io
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image

BASE_URL = "https://image.pollinations.ai/prompt/"
MODEL = "flux"
WIDTH = 1024
HEIGHT = 1024
SEED = int(os.environ.get("AVATAR_SEED", "42"))
RETRIES = 3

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


def generate(name: str, prompt: str) -> Path:
    url = BASE_URL + quote(prompt, safe="")
    params = {
        "model": MODEL,
        "width": WIDTH,
        "height": HEIGHT,
        "seed": SEED,
        "nologo": "true",
        "enhance": "false",
        "safe": "true",
    }
    last_error = None
    for attempt in range(1, RETRIES + 1):
        try:
            resp = requests.get(url, params=params, timeout=300)
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                # Pollinations returns JPEG; re-encode as PNG for the .png file.
                image = Image.open(io.BytesIO(resp.content)).convert("RGB")
                out = OUT_DIR / f"{name}.png"
                image.save(out, format="PNG")
                return out
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
        except requests.RequestException as exc:
            last_error = str(exc)
        if attempt < RETRIES:
            time.sleep(10 * attempt)
    raise RuntimeError(f"{name}: {last_error}")


def main() -> int:
    names = sys.argv[1:] or list(AVATARS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for name in names:
        if name not in AVATARS:
            print(f"Unknown avatar: {name}", file=sys.stderr)
            failed = True
            continue
        try:
            path = generate(name, AVATARS[name])
            with Image.open(path) as img:
                print(f"Saved {path} ({img.width}x{img.height})")
        except Exception as exc:  # report and continue with the next image
            print(f"Failed: {exc}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
