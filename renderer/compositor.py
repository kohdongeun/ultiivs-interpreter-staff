"""Builds each broadcast frame: animated avatar, live waveform, labels and subtitle."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audio import Clip
from .avatars import LANGUAGE_LABELS, AvatarConfig
from .face import MouthAnimator

WIDTH, HEIGHT = 1280, 720
AVATAR_SIZE = 600
BG_TOP = np.array([46, 28, 18], dtype=np.float32)  # deep navy (BGR)
BG_BOTTOM = np.array([24, 14, 10], dtype=np.float32)
TEXT = (245, 240, 235)
MUTED = (175, 165, 155)
BARS = 56

FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def load_font(size: int, path: str | None = None) -> ImageFont.ImageFont:
    for candidate in ([path] if path else []) + FONT_CANDIDATES:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size)


class Compositor:
    def __init__(self, config: AvatarConfig, font_path: str | None = None) -> None:
        self.cfg = config
        image = cv2.imread(str(config.image))
        if image is None:
            raise FileNotFoundError(config.image)
        self.animator = MouthAnimator(image, config)
        self.src_size = image.shape[0]

        grad = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]
        self.background = (BG_TOP * (1 - grad) + BG_BOTTOM * grad).repeat(WIDTH, axis=1)
        self.background = self.background.astype(np.uint8)

        # Rounded-corner mask for the avatar card.
        mask = np.zeros((AVATAR_SIZE, AVATAR_SIZE), np.uint8)
        r = 28
        cv2.rectangle(mask, (r, 0), (AVATAR_SIZE - r, AVATAR_SIZE), 255, -1)
        cv2.rectangle(mask, (0, r), (AVATAR_SIZE, AVATAR_SIZE - r), 255, -1)
        for cx, cy in [(r, r), (AVATAR_SIZE - r, r), (r, AVATAR_SIZE - r), (AVATAR_SIZE - r, AVATAR_SIZE - r)]:
            cv2.circle(mask, (cx, cy), r, 255, -1)
        self.card_mask = (mask.astype(np.float32) / 255.0)[..., None]
        self.card_x, self.card_y = 60, (HEIGHT - AVATAR_SIZE) // 2

        self.font_title = load_font(34, font_path)
        self.font_label = load_font(22, font_path)
        self.font_sub = load_font(30, font_path)

    def frame(self, t: float, opening: float, clip: Clip | None, clip_t: float) -> np.ndarray:
        """Render one BGR frame. ``t`` is wall time (idle motion), ``clip_t`` time within ``clip``."""
        canvas = self.background.copy()

        # Avatar with a slow breathing scale so it never looks frozen.
        face = self.animator.render(opening)
        # Scale stays >= 1 (zoom in only) so the crop never exceeds the source image.
        breathe = 1.0 + 0.006 * (0.5 + 0.5 * math.sin(t * 2 * math.pi / 4.5))
        crop = int(self.src_size / breathe)
        off = (self.src_size - crop) // 2
        face = face[off : off + crop, off : off + crop]
        face = cv2.resize(face, (AVATAR_SIZE, AVATAR_SIZE), interpolation=cv2.INTER_AREA)
        region = canvas[self.card_y : self.card_y + AVATAR_SIZE, self.card_x : self.card_x + AVATAR_SIZE]
        region[:] = (face * self.card_mask + region * (1 - self.card_mask)).astype(np.uint8)
        cv2.rectangle(
            canvas,
            (self.card_x - 2, self.card_y - 2),
            (self.card_x + AVATAR_SIZE + 1, self.card_y + AVATAR_SIZE + 1),
            self.cfg.accent_bgr, 2, lineType=cv2.LINE_AA,
        )

        speaking = clip is not None
        self._waveform(canvas, clip, clip_t, t)
        self._text(canvas, clip, speaking)
        return canvas

    def _waveform(self, canvas: np.ndarray, clip: Clip | None, clip_t: float, t: float) -> None:
        x0, x1, cy, max_h = 720, 1220, 360, 110
        if clip is not None:
            window = clip.window(clip_t)
            chunks = np.array_split(window, BARS)
            levels = np.array([np.sqrt(np.mean(c**2)) for c in chunks])
            levels = np.clip(levels / 0.18, 0, 1) ** 0.7
        else:
            # Idle: a faint, slowly travelling ripple.
            idx = np.arange(BARS)
            levels = 0.04 + 0.03 * (0.5 + 0.5 * np.sin(idx * 0.35 - t * 2.0))
        step = (x1 - x0) / BARS
        for i, level in enumerate(levels):
            h = max(int(level * max_h), 3)
            x = int(x0 + i * step + step / 2)
            fade = 0.45 + 0.55 * math.sin(math.pi * (i + 0.5) / BARS)
            colour = tuple(int(c * fade) for c in self.cfg.accent_bgr)
            cv2.line(canvas, (x, cy - h), (x, cy + h), colour, max(int(step * 0.55), 2), lineType=cv2.LINE_AA)

    def _text(self, canvas: np.ndarray, clip: Clip | None, speaking: bool) -> None:
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        accent_rgb = tuple(reversed(self.cfg.accent_bgr))
        draw.text((720, 120), self.cfg.display_name, font=self.font_title, fill=TEXT[::-1])
        status = "● LIVE INTERPRETING" if speaking else "○ STANDBY"
        draw.text((720, 168), status, font=self.font_label, fill=accent_rgb if speaking else MUTED[::-1])
        if clip is not None and clip.language:
            label = LANGUAGE_LABELS.get(clip.language, clip.language)
            draw.text((720, 200), label, font=self.font_label, fill=MUTED[::-1])
        if clip is not None and clip.subtitle:
            for i, line in enumerate(self._wrap(clip.subtitle, draw, 500)[:4]):
                draw.text((720, 500 + i * 40), line, font=self.font_sub, fill=TEXT[::-1])
        canvas[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def _wrap(self, text: str, draw: ImageDraw.ImageDraw, width: int) -> list[str]:
        lines: list[str] = []
        current = ""
        # Character-level wrap works for Korean (no spaces needed) and is fine for Latin text.
        for word in text.replace("\n", " ").split(" "):
            candidate = f"{current} {word}".strip()
            if draw.textlength(candidate, font=self.font_sub) <= width:
                current = candidate
                continue
            if current:
                lines.append(current)
            current = ""
            for ch in word:
                if draw.textlength(current + ch, font=self.font_sub) > width:
                    lines.append(current)
                    current = ""
                current += ch
        if current:
            lines.append(current)
        return lines
