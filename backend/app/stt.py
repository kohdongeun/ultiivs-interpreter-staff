"""Speech recognition with faster-whisper, restricted to the meeting's two languages."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import threading
from dataclasses import dataclass

import numpy as np

from . import config

log = logging.getLogger(__name__)


@dataclass
class Transcript:
    text: str
    language: str
    language_probability: float
    duration: float


def normalize(audio: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """Bring quiet meeting audio to a steady speech level (quiet input makes Whisper stop early)."""
    rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
    if rms < 1e-5:
        return audio
    gain = min(10 ** (target_dbfs / 20) / rms, 30.0)  # at most +30 dB
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


DEBUG_KEEP = 20


def save_debug_audio(audio: np.ndarray) -> None:
    """Keep the last few utterances as WAV files, to check what the meeting audio sounded like."""
    try:
        import wave

        folder = config.DATA_DIR / "debug_audio"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"utt-{time.strftime('%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        for old in sorted(folder.glob("utt-*.wav"))[:-DEBUG_KEEP]:
            old.unlink(missing_ok=True)
    except Exception:
        log.exception("save_debug_audio")


class Transcriber:
    def __init__(
        self,
        model_size: str = config.WHISPER_MODEL,
        device: str = config.WHISPER_DEVICE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
    ) -> None:
        self.model_size, self.device, self.compute_type = model_size, device, compute_type
        self._model = None
        self._lid_model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_size, device=self.device, compute_type=self.compute_type,
                    cpu_threads=os.cpu_count() or 4,  # default uses only 4 threads
                )
        return self._model

    def _load_lid(self):
        """Small model used only for language identification (falls back to the main model)."""
        with self._lock:
            if self._lid_model is None:
                if not config.WHISPER_LID_MODEL or config.WHISPER_LID_MODEL == self.model_size:
                    self._lid_model = False
                else:
                    from faster_whisper import WhisperModel

                    self._lid_model = WhisperModel(
                        config.WHISPER_LID_MODEL, device=self.device, compute_type=self.compute_type,
                        cpu_threads=os.cpu_count() or 4,
                    )
        return self._lid_model or self._load()

    def warm_up(self) -> None:
        self._load()
        self._load_lid()

    def transcribe_sync(self, audio: np.ndarray, languages: tuple[str, str]) -> Transcript:
        """``audio`` is 16 kHz mono float32. The language is chosen between ``languages`` only."""
        model = self._load()
        audio = normalize(audio)
        save_debug_audio(audio)
        # 1) Pick the language among the meeting's two only. Meeting audio (Zoom codecs, room
        #    noise) is often detected as English with low confidence, so never trust the
        #    unrestricted guess. Language detection only runs the encoder: cheap.
        _, _, all_probs = self._load_lid().detect_language(audio, vad_filter=True)
        probs = dict(all_probs or [])
        language = max(languages, key=lambda lang: probs.get(lang, 0.0))
        top3 = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        # 2) One decode, forced to that language. No initial prompt: a prompt listing glossary
        #    terms made Whisper "transcribe" the list itself on unclear audio. Temperature 0
        #    first: the full fallback ladder re-decodes up to five times (a 5 s utterance took
        #    90 s on a laptop CPU). Only if that yields nothing, one more try that may sample.
        text = ""
        for temperature in ((0.0,), (0.2, 0.4)):
            segments, _ = model.transcribe(
                audio,
                language=language,
                beam_size=5,
                temperature=temperature,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            segments = list(segments)
            for seg in segments:
                log.info(
                    "  seg %.1f-%.1fs no_speech=%.2f logprob=%.2f compress=%.2f %r",
                    seg.start, seg.end, seg.no_speech_prob, seg.avg_logprob, seg.compression_ratio, seg.text,
                )
            # Drop repetition loops (a typical hallucination); Whisper already skips non-speech.
            text = " ".join(seg.text.strip() for seg in segments if seg.compression_ratio < 2.4).strip()
            if text:
                break
        log.info("  lang %s (top: %s)", language, ", ".join(f"{k}={v:.2f}" for k, v in top3))
        return Transcript(
            text=text,
            language=language,
            language_probability=float(probs.get(language, 0.0)),
            duration=len(audio) / 16000,
        )

    async def transcribe(self, audio: np.ndarray, languages: tuple[str, str]) -> Transcript:
        return await asyncio.to_thread(self.transcribe_sync, audio, languages)
