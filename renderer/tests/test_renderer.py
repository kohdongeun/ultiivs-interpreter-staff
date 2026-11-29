"""Renderer tests. Need ffmpeg and the sample MP3s in assets/samples/."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from renderer.audio import make_clip, mouth_envelope
from renderer.avatars import AVATARS, ROOT
from renderer.compositor import AVATAR_SIZE, HEIGHT, WIDTH, Compositor
from renderer.engine import AvatarEngine, render_to_file
from renderer.face import MouthAnimator

SAMPLE = ROOT / "assets" / "samples" / "female_ko.mp3"


def test_envelope_follows_loudness():
    sr, fps = 24000, 30
    silence = np.zeros(sr, np.float32)
    tone = 0.3 * np.sin(np.linspace(0, 2 * np.pi * 220, sr)).astype(np.float32)
    env = mouth_envelope(np.concatenate([silence, tone, silence]), sr, fps)
    assert env[:25].max() < 0.05
    assert env[40:55].min() > 0.8
    assert env[-10:].max() < 0.1


@pytest.mark.parametrize("character", sorted(AVATARS))
def test_mouth_opening_changes_only_the_mouth(character):
    cfg = AVATARS[character]
    image = cv2.imread(str(cfg.image))
    animator = MouthAnimator(image, cfg)
    assert animator.render(0.0) is image
    opened = animator.render(0.8)
    diff = np.abs(opened.astype(int) - image.astype(int)).sum(axis=2) > 10
    ys, xs = np.nonzero(diff)
    assert len(ys) > 200
    assert abs(xs.mean() - cfg.mouth_x) < cfg.mouth_half_width
    assert ys.min() > cfg.lip_y - cfg.mouth_half_width


@pytest.mark.parametrize("character", sorted(AVATARS))
def test_avatar_is_visible_at_every_phase(character):
    comp = Compositor(AVATARS[character])
    for t in np.linspace(0, 9, 40):  # covers two full breathing cycles
        frame = comp.frame(float(t), 0.5, None, 0.0)
        assert frame.shape == (HEIGHT, WIDTH, 3)
        assert frame[60 : 60 + AVATAR_SIZE, 60 : 60 + AVATAR_SIZE].std() > 30


@pytest.mark.skipif(not SAMPLE.exists(), reason="voice samples not generated")
def test_render_to_file(tmp_path: Path):
    out = tmp_path / "demo.mp4"
    seconds = render_to_file("female", [(SAMPLE.read_bytes(), "안녕하세요", "ko")], str(out))
    assert out.stat().st_size > 50_000
    assert seconds > 5


class ListSink:
    def __init__(self):
        self.frames = []
        self.closed = False

    def send(self, frame):
        self.frames.append(frame)

    def close(self):
        self.closed = True


@pytest.mark.skipif(not SAMPLE.exists(), reason="voice samples not generated")
def test_realtime_engine_speaks_then_idles():
    sink = ListSink()
    engine = AvatarEngine("male", [sink], play_audio=False)
    clip = engine.speak(SAMPLE.read_bytes(), "테스트", "ko")
    started = time.perf_counter()
    engine.run(max_seconds=clip.duration + 1.0)
    elapsed = time.perf_counter() - started
    assert sink.closed
    assert abs(elapsed - (clip.duration + 1.0)) < 1.0  # real-time pacing
    assert len(sink.frames) >= int((clip.duration + 1.0) * 30) - 2
    assert engine.wait_until_idle(timeout=0)
