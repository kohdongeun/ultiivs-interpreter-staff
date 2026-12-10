"""End-of-utterance detection for consecutive interpretation.

Audio arrives as 16 kHz mono float32 chunks. An utterance starts when speech
is detected and ends after ``silence_seconds`` of silence (1.8 s by default)
or when ``flush()`` is called (the app's manual "interpret now" signal).
While ``suspended`` (the avatar is speaking) input is discarded so the
interpreter never transcribes its own voice.
"""

from __future__ import annotations

from collections import deque

import numpy as np

FRAME_SECONDS = 0.03


class UtteranceSegmenter:
    def __init__(
        self,
        sample_rate: int = 16000,
        silence_seconds: float = 1.8,
        min_speech_seconds: float = 0.4,
        max_utterance_seconds: float = 60.0,
        pre_roll_seconds: float = 0.3,
        threshold_db: float = 12.0,
        min_level_db: float = -50.0,
    ) -> None:
        self.sr = sample_rate
        self.frame = int(sample_rate * FRAME_SECONDS)
        self.silence_frames = int(round(silence_seconds / FRAME_SECONDS))
        self.min_speech_frames = int(round(min_speech_seconds / FRAME_SECONDS))
        self.max_frames = int(max_utterance_seconds / FRAME_SECONDS)
        self.threshold_db = threshold_db
        self.min_level_db = min_level_db
        self.noise_db = -60.0
        self._pending = np.zeros(0, np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=int(pre_roll_seconds / FRAME_SECONDS))
        self._suspended = False
        self._reset()

    def _reset(self) -> None:
        self._frames: list[np.ndarray] = []
        self._in_speech = False
        self._speech_frames = 0
        self._onset = 0
        self._silence_run = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def suspended(self) -> bool:
        return self._suspended

    def suspend(self) -> None:
        """Drop input (and any partial utterance) until resume()."""
        self._suspended = True
        self._pending = np.zeros(0, np.float32)
        self._pre_roll.clear()
        self._reset()

    def resume(self) -> None:
        self._suspended = False

    def _is_speech(self, frame: np.ndarray) -> bool:
        db = 20 * np.log10(np.sqrt(np.mean(frame**2)) + 1e-9)
        speech = db > max(self.noise_db + self.threshold_db, self.min_level_db)
        if not speech:
            # Track the noise floor slowly, only from non-speech frames.
            self.noise_db = 0.95 * self.noise_db + 0.05 * db if db > -90 else self.noise_db
        return speech

    def feed(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Add audio; return any utterances completed by it."""
        if self._suspended:
            return []
        done: list[np.ndarray] = []
        self._pending = np.concatenate([self._pending, chunk.astype(np.float32)])
        n = len(self._pending) // self.frame
        for i in range(n):
            frame = self._pending[i * self.frame : (i + 1) * self.frame]
            utterance = self._step(frame)
            if utterance is not None:
                done.append(utterance)
        self._pending = self._pending[n * self.frame :]
        return done

    def _step(self, frame: np.ndarray) -> np.ndarray | None:
        speech = self._is_speech(frame)
        if not self._in_speech:
            if speech:
                self._onset += 1
                self._frames.append(frame)
                if self._onset >= 3:  # 90 ms of speech starts an utterance
                    self._in_speech = True
                    self._speech_frames = self._onset
                    self._frames = list(self._pre_roll) + self._frames
                    self._pre_roll.clear()
            else:
                for f in self._frames:
                    self._pre_roll.append(f)
                self._frames = []
                self._onset = 0
                self._pre_roll.append(frame)
            return None

        self._frames.append(frame)
        if speech:
            self._speech_frames += 1
            self._silence_run = 0
        else:
            self._silence_run += 1
        if self._silence_run >= self.silence_frames or len(self._frames) >= self.max_frames:
            return self._emit()
        return None

    def _emit(self) -> np.ndarray | None:
        frames, speech_frames, silence = self._frames, self._speech_frames, self._silence_run
        self._reset()
        if speech_frames < self.min_speech_frames:
            return None
        # Keep 0.3 s of the trailing silence, drop the rest.
        keep_tail = int(0.3 / FRAME_SECONDS)
        if silence > keep_tail:
            frames = frames[: len(frames) - (silence - keep_tail)]
        return np.concatenate(frames)

    def flush(self) -> np.ndarray | None:
        """Manual signal: end the current utterance now (returns None if no speech)."""
        if not self._in_speech:
            self._frames, self._onset = [], 0
            return None
        return self._emit()
