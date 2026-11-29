"""Speech recognition with faster-whisper, restricted to the meeting's two languages."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

import numpy as np

from . import config
from .glossary import recognition_hints


@dataclass
class Transcript:
    text: str
    language: str
    language_probability: float
    duration: float


class Transcriber:
    def __init__(
        self,
        model_size: str = config.WHISPER_MODEL,
        device: str = config.WHISPER_DEVICE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
    ) -> None:
        self.model_size, self.device, self.compute_type = model_size, device, compute_type
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_size, device=self.device, compute_type=self.compute_type
                )
        return self._model

    def warm_up(self) -> None:
        self._load()

    def transcribe_sync(self, audio: np.ndarray, languages: tuple[str, str]) -> Transcript:
        """``audio`` is 16 kHz mono float32. The language is chosen between ``languages`` only."""
        model = self._load()
        options = dict(beam_size=5, vad_filter=True, condition_on_previous_text=False)
        # One pass: let Whisper detect the language while transcribing. Only if it
        # picks a language outside the meeting pair do we transcribe again, forced
        # to the more likely of the two.
        segments, info = model.transcribe(audio, **options)
        probs = dict(info.all_language_probs or [])
        language = max(languages, key=lambda lang: probs.get(lang, 0.0))
        if info.language == language:
            text = " ".join(s.text.strip() for s in segments).strip()
        else:
            segments, _ = model.transcribe(
                audio, language=language, initial_prompt=recognition_hints(language), **options
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(
            text=text,
            language=language,
            language_probability=float(probs.get(language, 0.0)),
            duration=len(audio) / 16000,
        )

    async def transcribe(self, audio: np.ndarray, languages: tuple[str, str]) -> Transcript:
        return await asyncio.to_thread(self.transcribe_sync, audio, languages)
