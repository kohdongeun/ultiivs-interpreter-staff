"""Real-time avatar engine.

``AvatarEngine`` runs a fixed-rate render loop. Utterances (MP3 audio plus an
optional subtitle) are queued with ``speak()``; the engine plays each one in
order, drives the mouth from the audio envelope and shows the live waveform.
Frames go to one or more sinks: the OBS virtual camera, a video file, or a
callback.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from typing import Callable, Protocol

import numpy as np

from .audio import Clip, make_clip
from .avatars import AVATARS
from .compositor import HEIGHT, WIDTH, Compositor

FPS = 30


class FrameSink(Protocol):
    def send(self, frame_bgr: np.ndarray) -> None: ...
    def close(self) -> None: ...


class VirtualCameraSink:
    """Sends frames to the OBS Virtual Camera (or another pyvirtualcam backend)."""

    def __init__(self, fps: int = FPS, device: str | None = None) -> None:
        import pyvirtualcam

        self.cam = pyvirtualcam.Camera(
            width=WIDTH, height=HEIGHT, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR, device=device
        )
        print(f"Virtual camera: {self.cam.device}")

    def send(self, frame_bgr: np.ndarray) -> None:
        self.cam.send(frame_bgr)

    def close(self) -> None:
        self.cam.close()


class AudioPlayer:
    """Plays clips on the default output device so OBS can capture them."""

    def __init__(self) -> None:
        try:
            import sounddevice

            self.sd = sounddevice
        except Exception as exc:  # no audio device or library
            print(f"Audio playback disabled ({exc}); install sounddevice to hear the voice.")
            self.sd = None

    def play(self, clip: Clip) -> None:
        if self.sd is not None:
            self.sd.play(clip.pcm, clip.sample_rate)

    def stop(self) -> None:
        if self.sd is not None:
            self.sd.stop()


class AvatarEngine:
    def __init__(
        self,
        character: str,
        sinks: list[FrameSink],
        fps: int = FPS,
        play_audio: bool = True,
        font_path: str | None = None,
        on_frame: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.compositor = Compositor(AVATARS[character], font_path)
        self.sinks = sinks
        self.fps = fps
        self.player = AudioPlayer() if play_audio else None
        self.on_frame = on_frame
        self._queue: queue.Queue[Clip] = queue.Queue()
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()

    def speak(self, audio_mp3: bytes, subtitle: str = "", language: str = "") -> Clip:
        """Queue an utterance; returns the decoded clip."""
        clip = make_clip(audio_mp3, self.fps, subtitle, language)
        self._idle.clear()
        self._queue.put(clip)
        return clip

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def stop(self) -> None:
        self._stop.set()

    def run(self, max_seconds: float | None = None) -> None:
        """Render in real time until ``stop()`` (or ``max_seconds``)."""
        start = time.perf_counter()
        frame_no = 0
        clip: Clip | None = None
        clip_start = 0.0
        try:
            while not self._stop.is_set():
                t = frame_no / self.fps
                if max_seconds is not None and t >= max_seconds:
                    break
                if clip is None:
                    try:
                        clip = self._queue.get_nowait()
                        clip_start = time.perf_counter()
                        if self.player:
                            self.player.play(clip)
                    except queue.Empty:
                        self._idle.set()
                # The clip position follows the audio clock, so a slow frame never
                # lets the mouth drift away from the sound.
                clip_frame = int((time.perf_counter() - clip_start) * self.fps) if clip else 0
                if clip is not None and clip_frame >= clip.frame_count:
                    clip = None
                    clip_frame = 0
                frame = self._render(t, clip, clip_frame)
                frame_no += 1
                # Pace to wall-clock so mouth and audio stay in sync.
                delay = start + frame_no / self.fps - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                for sink in self.sinks:
                    sink.send(frame)
        finally:
            if self.player:
                self.player.stop()
            for sink in self.sinks:
                sink.close()

    def _render(self, t: float, clip: Clip | None, clip_frame: int) -> np.ndarray:
        opening = clip.envelope[clip_frame] if clip is not None else 0.0
        frame = self.compositor.frame(t, opening, clip, clip_frame / self.fps)
        if self.on_frame:
            self.on_frame(frame)
        return frame


def render_to_file(
    character: str,
    clips: list[tuple[bytes, str, str]],
    output: str,
    fps: int = FPS,
    lead_in: float = 0.6,
    gap: float = 0.8,
    font_path: str | None = None,
) -> float:
    """Offline render (no real-time pacing) of utterances to an MP4 with audio.

    ``clips`` is a list of (mp3_bytes, subtitle, language). Returns duration in seconds.
    """
    compositor = Compositor(AVATARS[character], font_path)
    decoded = [make_clip(mp3, fps, sub, lang) for mp3, sub, lang in clips]
    sr = decoded[0].sample_rate if decoded else 24000

    timeline: list[tuple[int, Clip]] = []
    audio_parts: list[np.ndarray] = [np.zeros(int(lead_in * sr), np.float32)]
    frame_cursor = int(lead_in * fps)
    for clip in decoded:
        timeline.append((frame_cursor, clip))
        # Pad each clip's audio to whole frames so audio and video stay aligned.
        padded = np.zeros(clip.frame_count * sr // fps, np.float32)
        padded[: min(len(clip.pcm), len(padded))] = clip.pcm[: len(padded)]
        audio_parts.append(padded)
        audio_parts.append(np.zeros(int(gap * sr), np.float32))
        frame_cursor += clip.frame_count + int(gap * fps)
    total_frames = frame_cursor
    audio = np.concatenate(audio_parts)

    wav = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    audio_path = output + ".tmp.pcm"
    with open(audio_path, "wb") as fh:
        fh.write(wav)

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "pipe:0",
            "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", audio_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", "-shortest", output,
        ],
        stdin=subprocess.PIPE,
    )
    try:
        seg = 0
        for f in range(total_frames):
            while seg + 1 < len(timeline) and f >= timeline[seg + 1][0]:
                seg += 1
            clip, clip_frame = None, 0
            if timeline:
                begin, candidate = timeline[seg]
                if begin <= f < begin + candidate.frame_count:
                    clip, clip_frame = candidate, f - begin
            opening = clip.envelope[clip_frame] if clip is not None else 0.0
            frame = compositor.frame(f / fps, opening, clip, clip_frame / fps)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the video")
    finally:
        import os

        if os.path.exists(audio_path):
            os.remove(audio_path)
    return total_frames / fps
