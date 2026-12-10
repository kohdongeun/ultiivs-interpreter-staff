"""Audio decoding and mouth-opening envelope."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 24000  # edge-tts output rate


def decode_to_pcm(audio: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode MP3 (or any FFmpeg-readable) bytes to mono float32 in [-1, 1].

    Uses PyAV (FFmpeg libraries bundled in its wheel, already a faster-whisper dependency), so no
    ffmpeg executable is needed: the Windows desktop program has none.
    """
    import av

    chunks = []
    with av.open(io.BytesIO(audio)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


@dataclass
class Clip:
    """A decoded utterance with a per-frame mouth-opening envelope."""

    pcm: np.ndarray
    sample_rate: int
    fps: int
    envelope: np.ndarray  # one value in [0, 1] per video frame
    mp3: bytes = b""
    subtitle: str = ""
    language: str = ""

    @property
    def duration(self) -> float:
        return len(self.pcm) / self.sample_rate

    @property
    def frame_count(self) -> int:
        return len(self.envelope)

    def window(self, t: float, seconds: float = 0.6) -> np.ndarray:
        """Samples centred on time ``t`` for the waveform display."""
        half = int(seconds * self.sample_rate / 2)
        centre = int(t * self.sample_rate)
        start, end = centre - half, centre + half
        out = np.zeros(end - start, dtype=np.float32)
        src_start, src_end = max(start, 0), min(end, len(self.pcm))
        if src_end > src_start:
            out[src_start - start : src_end - start] = self.pcm[src_start:src_end]
        return out


def mouth_envelope(pcm: np.ndarray, sample_rate: int, fps: int) -> np.ndarray:
    """Turn audio loudness into a smooth 0..1 mouth-opening curve, one value per frame."""
    hop = sample_rate // fps
    frames = max(1, int(np.ceil(len(pcm) / hop)))
    padded = np.zeros(frames * hop, dtype=np.float32)
    padded[: len(pcm)] = pcm
    rms = np.sqrt(np.mean(padded.reshape(frames, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)

    # Normalise against this clip's own loud parts so quiet and loud voices both animate.
    voiced = db[db > -50]
    ceiling = np.percentile(voiced, 90) if len(voiced) else -20.0
    floor = ceiling - 28.0
    raw = np.clip((db - floor) / (ceiling - floor), 0.0, 1.0) ** 1.3

    # Fast attack, slower release: mouths open quickly and close a little lazily.
    env = np.zeros_like(raw)
    level = 0.0
    for i, target in enumerate(raw):
        coeff = 0.65 if target > level else 0.35
        level += coeff * (target - level)
        env[i] = level
    return env


def make_clip(
    audio: bytes, fps: int, subtitle: str = "", language: str = ""
) -> Clip:
    pcm = decode_to_pcm(audio)
    return Clip(
        pcm=pcm,
        sample_rate=SAMPLE_RATE,
        fps=fps,
        envelope=mouth_envelope(pcm, SAMPLE_RATE, fps),
        mp3=audio,
        subtitle=subtitle,
        language=language,
    )
