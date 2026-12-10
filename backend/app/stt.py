"""Speech recognition with faster-whisper, restricted to the meeting's two languages."""

from __future__ import annotations

import asyncio
import os
import threading
from dataclasses import dataclass

import numpy as np

from . import config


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
                    self.model_size, device=self.device, compute_type=self.compute_type,
                    cpu_threads=os.cpu_count() or 4,  # default uses only 4 threads
                )
        return self._model

    def warm_up(self) -> None:
        self._load()

    def transcribe_sync(self, audio: np.ndarray, languages: tuple[str, str]) -> Transcript:
        """``audio`` is 16 kHz mono float32. The language is chosen between ``languages`` only."""
        model = self._load()
        # 1) Pick the language among the meeting's two only. Meeting audio (Zoom codecs, room
        #    noise) is often detected as English with low confidence, so never trust the
        #    unrestricted guess. Language detection only runs the encoder: cheap.
        _, _, all_probs = model.detect_language(audio, vad_filter=True)
        probs = dict(all_probs or [])
        language = max(languages, key=lambda lang: probs.get(lang, 0.0))
        # 2) One decode, forced to that language. No initial prompt: a prompt listing glossary
        #    terms made Whisper "transcribe" the list itself on unclear audio. Temperature 0 with
        #    no fallback: the fallback re-decodes up to five times and is what made a 5 s
        #    utterance take 90 s on a laptop CPU.
        segments, _ = model.transcribe(
            audio,
            language=language,
            beam_size=5,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        kept = [
            s.text.strip() for s in segments
            # Drop what Whisper itself marks as probably not speech (noise "hallucinations").
            if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0) and s.compression_ratio < 2.4
        ]
        return Transcript(
            text=" ".join(t for t in kept if t).strip(),
            language=language,
            language_probability=float(probs.get(language, 0.0)),
            duration=len(audio) / 16000,
        )

    async def transcribe(self, audio: np.ndarray, languages: tuple[str, str]) -> Transcript:
        return await asyncio.to_thread(self.transcribe_sync, audio, languages)
