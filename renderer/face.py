"""Mouth animation by image warping.

The lower lip and jaw are pulled down (and the upper lip lifted slightly) with
a smooth displacement field; the gap that opens between the lips is filled
with a soft, dark mouth interior. No 3D model or landmark detector is needed,
only the lip-line coordinates from ``AvatarConfig``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .avatars import AvatarConfig


class MouthAnimator:
    def __init__(self, image: np.ndarray, config: AvatarConfig) -> None:
        self.base = image
        self.cfg = config
        hw = config.mouth_half_width
        self.max_drop = 0.30 * hw  # lower lip/jaw travel at full opening (px)
        self.max_lift = 0.06 * hw  # upper lip travel at full opening (px)

        # Work only on a patch around the mouth for speed.
        pad_x, pad_up, pad_down = int(hw * 1.8), int(hw * 0.9), int(hw * 2.6)
        h, w = image.shape[:2]
        self.x0 = max(config.mouth_x - pad_x, 0)
        self.x1 = min(config.mouth_x + pad_x, w)
        self.y0 = max(config.lip_y - pad_up, 0)
        self.y1 = min(config.lip_y + pad_down, h)
        self.patch = image[self.y0 : self.y1, self.x0 : self.x1].astype(np.float32)

        ys, xs = np.mgrid[self.y0 : self.y1, self.x0 : self.x1].astype(np.float32)
        self.xs, self.ys = xs, ys
        dx = (xs - config.mouth_x) / (hw * 1.25)
        # Horizontal falloff: full in the centre, zero past the mouth corners.
        self.wx = np.where(np.abs(dx) < 1, 0.5 * (1 + np.cos(np.pi * dx)), 0.0)
        # The lip line is a gentle curve: centre at lip_y, corners offset by lip_curve.
        corner = np.clip(np.abs(xs - config.mouth_x) / hw, 0.0, 1.0)
        self.seam = config.lip_y + config.lip_curve * corner**2
        # Fade the opening out before the corners so no dark line runs past them.
        self.edge = np.clip((self.wx - 0.12) / 0.35, 0.0, 1.0)
        below = ys - self.seam
        # Jaw falloff: whole lower lip and chin move, fading out towards the neck.
        self.w_down = np.clip(1.0 - (below - hw * 0.9) / (hw * 1.6), 0.0, 1.0) * (below >= 0)
        # Upper lip falloff: only the lip itself lifts.
        self.w_up = np.clip(1.0 + below / (hw * 0.45), 0.0, 1.0) * (below < 0)

        # Mouth interior colour: dark, warm, a little lighter towards the top (teeth shadow).
        self.inner_dark = np.array([28, 22, 48], dtype=np.float32)
        self.inner_teeth = np.array([170, 175, 190], dtype=np.float32)

    def render(self, opening: float) -> np.ndarray:
        """Return the full avatar image with the mouth ``opening`` in [0, 1]."""
        opening = float(np.clip(opening, 0.0, 1.0))
        if opening < 0.02:
            return self.base
        drop = self.max_drop * opening * self.wx * self.w_down
        lift = self.max_lift * opening * self.wx * self.w_up
        src_y = self.ys - drop + lift
        warped = cv2.remap(
            self.patch, self.xs - self.x0, src_y - self.y0,
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

        lip = self.seam
        # Pixels whose source crossed the lip line are inside the open mouth.
        inside = ((self.ys >= lip) & (src_y < lip)) | ((self.ys < lip) & (src_y >= lip))
        mask = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.4) * self.edge

        gap_top = lip - self.max_lift * opening
        gap_h = max(self.max_drop * opening, 1.0)
        rel = np.clip((self.ys - gap_top) / gap_h, 0.0, 1.0)[..., None]
        teeth = np.clip(1.0 - rel / 0.3, 0.0, 1.0) * min(opening * 1.5, 1.0) * 0.55
        interior = self.inner_dark * (1 - teeth) + self.inner_teeth * teeth

        patch = warped * (1 - mask[..., None]) + interior * mask[..., None]
        frame = self.base.copy()
        frame[self.y0 : self.y1, self.x0 : self.x1] = np.clip(patch, 0, 255).astype(np.uint8)
        return frame
