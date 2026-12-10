"""One interpreted meeting: bot, media bridge, interpretation pipeline and minutes.

Pipeline per utterance (strictly sequential, as consecutive interpretation is):
  meeting audio -> segmenter (1.8 s silence or manual signal) -> faster-whisper
  -> Claude interpretation into the other meeting language -> edge-tts in the
  chosen character's voice -> played into the meeting while the avatar's mouth
  moves. Capture is blocked while the voice plays (echo prevention).
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import sys
import time
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import cv2
import httpx
import numpy as np

from . import config
from .interpreter import Interpreter, Turn
from .minutes import MinutesWriter, save_minutes
from .segmenter import UtteranceSegmenter
from .stt import Transcriber
from .tts import synthesize

log = logging.getLogger(__name__)


class PageBridge:
    """Server -> page side of the binding transport, with the WebSocket's send API."""

    def __init__(self, frame) -> None:
        self.frame = frame

    async def _deliver(self, kind: str, data: str) -> None:
        await self.frame.evaluate(
            "([k, d]) => window.__interpBridge && window.__interpBridge.receive(k, d)", [kind, data]
        )

    async def send_bytes(self, data: bytes) -> None:
        await self._deliver("bin", base64.b64encode(data).decode("ascii"))

    async def send_text(self, text: str) -> None:
        await self._deliver("text", text)

sys.path.insert(0, str(config.REPO_ROOT))
from renderer.audio import Clip, make_clip  # noqa: E402
from renderer.avatars import AVATARS  # noqa: E402
from renderer.compositor import Compositor  # noqa: E402

GREETINGS = {
    "ko": "안녕하십니까. 오늘 회의의 순차통역을 맡은 AI 통역사입니다. 발언을 마치시면 바로 통역해 드리겠습니다.",
    "id": "Selamat datang, Bapak dan Ibu. Saya penerjemah AI untuk rapat hari ini. Setelah Anda selesai berbicara, saya akan langsung menerjemahkannya.",
    "en": "Hello everyone. I am the AI interpreter for today's meeting. When you finish speaking, I will interpret right away.",
}
FAREWELLS = {
    "ko": "통역을 마칩니다. 회의록은 곧 전달해 드리겠습니다. 감사합니다.",
    "id": "Sesi penerjemahan selesai. Notulen rapat akan segera dikirimkan. Terima kasih.",
    "en": "This concludes the interpretation. The minutes will be sent shortly. Thank you.",
}

MSG_VIDEO, MSG_AUDIO, MSG_PCM = 0x01, 0x02, 0x10


@dataclass
class MeetingRequest:
    meeting_url: str
    languages: tuple[str, str]
    character: str
    briefing: str = ""
    display_name: str = config.BOT_DISPLAY_NAME
    passcode: str | None = None
    callback_url: str | None = None


@dataclass
class Services:
    """Shared, expensive components (one Whisper model, one API client per process)."""

    transcriber: Transcriber = field(default_factory=Transcriber)
    interpreter: Interpreter | None = None
    minutes_writer: MinutesWriter | None = None

    def get_interpreter(self) -> Interpreter:
        if self.interpreter is None:
            self.interpreter = Interpreter()
        return self.interpreter

    def get_minutes_writer(self) -> MinutesWriter:
        if self.minutes_writer is None:
            self.minutes_writer = MinutesWriter()
        return self.minutes_writer


class AvatarStreamer:
    """Renders avatar frames and pushes them to the meeting page as JPEG."""

    def __init__(self, character: str, fps: int = config.VIDEO_FPS) -> None:
        self.compositor = Compositor(AVATARS[character])
        self.fps = fps
        self.clip: Clip | None = None
        self.clip_started = 0.0
        self._start = time.perf_counter()

    def start_clip(self, clip: Clip) -> None:
        self.clip, self.clip_started = clip, time.perf_counter()

    def end_clip(self) -> None:
        self.clip = None

    def render_jpeg(self) -> bytes:
        now = time.perf_counter()
        clip, clip_t = self.clip, now - self.clip_started
        if clip is not None and clip_t >= clip.duration:
            clip = None
        opening = float(clip.envelope[min(int(clip_t * clip.fps), clip.frame_count - 1)]) if clip else 0.0
        frame = self.compositor.frame(now - self._start, opening, clip, clip_t if clip else 0.0)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.VIDEO_JPEG_QUALITY])
        return buf.tobytes() if ok else b""


class MeetingSession:
    def __init__(self, request: MeetingRequest, services: Services, bot_factory=None) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.request = request
        self.services = services
        self.status = "created"
        self.detail = ""
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.ended_at: str | None = None
        self.transcript: list[dict[str, Any]] = []
        self.minutes: dict | None = None
        self.error: str | None = None

        self.segmenter = UtteranceSegmenter(silence_seconds=config.SILENCE_SECONDS)
        self.avatar = AvatarStreamer(request.character)
        self.bridge = None  # WebSocket from the meeting page
        self.bridge_ready = asyncio.Event()
        self._utterances: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self._speech: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        self._playback: dict[int, asyncio.Event] = {}
        self._clips: dict[int, Clip] = {}
        self._next_clip = 1
        self._speak_lock = asyncio.Lock()
        self._heard_samples = 0  # PCM received from the meeting since the last report
        self._heard_peak = 0.0
        self._audio_sources = 0
        self._subscribers: list[asyncio.Queue] = []
        self._tasks: list[asyncio.Task] = []
        self._worker_task: asyncio.Task | None = None
        self._t0 = time.monotonic()
        from .meeting_bot import MeetingBot

        factory = bot_factory or MeetingBot
        self.bot = factory(
            self.id, request.meeting_url, request.display_name, self._on_bot_status, request.passcode
        )
        if hasattr(self.bot, "on_bridge"):
            self.bot.on_bridge = self._on_page_bridge
        self._page_bridges: dict[Any, PageBridge] = {}

    # ---- lifecycle -------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "meeting_id": self.id,
            "status": self.status,
            "detail": self.detail,
            "meeting_url": self.request.meeting_url,
            "languages": list(self.request.languages),
            "character": self.request.character,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "utterances": len(self.transcript),
            "error": self.error,
        }

    async def start(self) -> None:
        self._tasks.append(asyncio.create_task(self._run()))

    async def _run(self) -> None:
        # Load (and on first use download) the Whisper model while joining, so the
        # first utterance does not pay for it.
        warm_up = asyncio.create_task(asyncio.to_thread(self.services.transcriber.warm_up))
        try:
            await self.bot.join()
            await asyncio.wait_for(self.bridge_ready.wait(), timeout=30)
            await warm_up
            await self._set_status("live", "Interpreting")
            self._tasks.append(asyncio.create_task(self._video_loop()))
            self._worker_task = asyncio.create_task(self._worker())
            self._tasks.append(self._worker_task)
            self._tasks.append(asyncio.create_task(self._listen_monitor()))
            for lang in self.request.languages:
                await self.speak(GREETINGS[lang], lang)
        except Exception as exc:
            # Some errors (NotImplementedError, TimeoutError) have no message: show the type too.
            log.exception("Join failed")
            self.error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            await self._set_status("failed", f"Join failed: {self.error}")
            # Do not leave a silent bot sitting in the meeting.
            for task in self._tasks:
                task.cancel()
            try:
                await self.bot.leave()
            except Exception:
                log.exception("Leaving after a failed join")

    async def end(self) -> dict:
        """Leave the meeting, write bilingual minutes, save them and notify the app."""
        if self.status in ("ending", "ended"):
            return self.minutes or {}
        was_live = self.status == "live"
        await self._set_status("ending", "Finishing the last interpretation")
        # Interpret anything still being said, then let the worker drain.
        tail = self.segmenter.flush()
        if tail is not None:
            await self._utterances.put(tail)
        await self._utterances.put(None)
        if self._worker_task is not None:
            await asyncio.wait([self._worker_task], timeout=120)
        if was_live:
            try:
                await self.speak(FAREWELLS[self.request.languages[0]], self.request.languages[0])
            except Exception:
                pass
        for task in self._tasks:
            task.cancel()
        try:
            await self.bot.leave()
        except Exception as exc:
            self.detail = f"Leave failed: {exc}"
        self.ended_at = datetime.now(timezone.utc).isoformat()

        await self._set_status("ending", "Writing minutes")
        meta = {
            "meeting_url": self.request.meeting_url,
            "character": self.request.character,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }
        try:
            minutes = await self.services.get_minutes_writer().write(
                self.request.languages, self.transcript, self.request.briefing
            )
            saved = save_minutes(self.id, minutes, self.request.languages, meta, self.transcript)
            self.minutes = {"files": {k: saved[k] for k in ("json", "markdown")}, **saved["data"]}
            await self._emit({"type": "minutes", "minutes": self.minutes})
            await self._deliver_callback()
            await self._set_status("ended", "Minutes saved")
        except Exception as exc:
            self.error = f"Minutes failed: {exc}"
            await self._set_status("ended", self.error)
            self.minutes = {"meeting_id": self.id, "error": self.error, "transcript": self.transcript}
        return self.minutes

    async def _deliver_callback(self) -> None:
        if not self.request.callback_url:
            return
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(self.request.callback_url, json={"type": "minutes", **self.minutes})
                self.detail = f"Minutes sent to app (HTTP {resp.status_code})"
        except Exception as exc:
            self.detail = f"Could not deliver minutes to callback: {exc}"

    # ---- events to the app -----------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.append(q)
        q.put_nowait({"type": "status", **self.summary()})
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    async def _emit(self, event: dict) -> None:
        for q in list(self._subscribers):
            q.put_nowait(event)

    async def _set_status(self, status: str, detail: str = "") -> None:
        self.status, self.detail = status, detail
        await self._emit({"type": "status", **self.summary()})

    async def _on_bot_status(self, status: str, detail: str) -> None:
        if self.status not in ("live", "ending", "ended"):
            await self._set_status(status, detail)

    # ---- media bridge ----------------------------------------------------------
    async def _on_page_bridge(self, frame, kind: str, payload: str) -> None:
        """Bridge messages arriving through the Playwright binding (no WebSocket involved)."""
        bridge = self._page_bridges.get(frame)
        if bridge is None:
            bridge = self._page_bridges[frame] = PageBridge(frame)
        if kind == "bin":
            await self.on_bridge_binary(base64.b64decode(payload))
            return
        if json.loads(payload).get("type") == "hello":
            await self.attach_bridge(bridge)
        await self.on_bridge_text(payload, bridge)

    async def attach_bridge(self, ws) -> None:
        # Every frame of the meeting page runs the bridge; the top frame (sent in "hello")
        # is the one whose camera/mic the meeting uses, so it receives video and speech.
        if self.bridge is None:
            self.bridge = ws
        self.bridge_ready.set()

    def detach_bridge(self, ws) -> None:
        if self.bridge is ws:
            self.bridge = None
            self.bridge_ready.clear()

    async def on_bridge_binary(self, data: bytes) -> None:
        if not data or data[0] != MSG_PCM or self.status != "live":
            return
        pcm = np.frombuffer(data[1:], dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size:
            self._heard_samples += pcm.size
            self._heard_peak = max(self._heard_peak, float(np.sqrt(np.mean(pcm * pcm))))
        for utterance in self.segmenter.feed(pcm):
            await self._utterances.put(utterance)

    async def on_bridge_text(self, message: str, ws=None) -> None:
        msg = json.loads(message)
        kind = msg.get("type")
        if kind == "hello":
            log.info("Bridge connected from %s (top=%s, transport=%s)", msg.get("href"), msg.get("top"), msg.get("transport"))
            if msg.get("top") and ws is not None:
                self.bridge = ws
            return
        if kind == "playback_started" and msg.get("id") in self._clips:
            self.avatar.start_clip(self._clips[msg["id"]])
        elif kind == "playback_ended":
            event = self._playback.get(msg.get("id"))
            if event:
                event.set()
        elif kind == "log":
            text = msg.get("message", "")
            log.info("bridge: %s", text)
            if text.startswith("capturing audio track"):
                self._audio_sources += 1

    async def _listen_monitor(self) -> None:
        """Report to the app whether meeting audio is reaching us, and keep the bot's audio joined."""
        while True:
            await asyncio.sleep(3.0)
            receiving = self._heard_samples > 0
            level_db = round(20 * np.log10(self._heard_peak), 1) if self._heard_peak > 0 else None
            await self._emit({
                "type": "audio", "receiving": receiving, "level_db": level_db,
                "sources": self._audio_sources, "speaking": self.segmenter.suspended,
            })
            self._heard_samples, self._heard_peak = 0, 0.0
            try:
                await self.bot.ensure_audio()
            except Exception:
                log.exception("ensure_audio")

    async def manual_interpret(self) -> bool:
        """App's manual signal: interpret what has been said so far right now."""
        utterance = self.segmenter.flush()
        if utterance is None:
            return False
        await self._utterances.put(utterance)
        return True

    async def _video_loop(self) -> None:
        while True:
            started = time.perf_counter()
            interval = 1.0 / (self.avatar.fps if self.avatar.clip is not None else config.VIDEO_IDLE_FPS)
            ws = self.bridge
            if ws is not None:
                jpeg = await asyncio.to_thread(self.avatar.render_jpeg)
                try:
                    await ws.send_bytes(bytes([MSG_VIDEO]) + jpeg)
                except Exception:
                    pass
            await asyncio.sleep(max(0.0, interval - (time.perf_counter() - started)))

    # ---- speaking (echo-safe) --------------------------------------------------
    async def speak(self, text: str, language: str) -> None:
        async with self._speak_lock:
            mp3 = await synthesize(text, self.request.character, language)
            clip = await asyncio.to_thread(make_clip, mp3, 30, text, language)
            clip_id = self._next_clip
            self._next_clip += 1
            self._clips[clip_id] = clip
            done = asyncio.Event()
            self._playback[clip_id] = done
            ws = self.bridge
            # Block capture on both sides before the voice starts.
            self.segmenter.suspend()
            try:
                if ws is None:
                    raise RuntimeError("Meeting page is not connected")
                await ws.send_text(json.dumps({"type": "capture", "enabled": False}))
                await ws.send_bytes(bytes([MSG_AUDIO]) + struct.pack(">I", clip_id) + mp3)
                await asyncio.wait_for(done.wait(), timeout=clip.duration + 10)
            finally:
                self.avatar.end_clip()
                self._clips.pop(clip_id, None)
                self._playback.pop(clip_id, None)
                await asyncio.sleep(config.ECHO_TAIL_SECONDS)
                self.segmenter.resume()
                if self.bridge is not None:
                    try:
                        await self.bridge.send_text(json.dumps({"type": "capture", "enabled": True}))
                    except Exception:
                        pass

    # ---- interpretation pipeline -------------------------------------------------
    def _other(self, language: str) -> str:
        a, b = self.request.languages
        return b if language == a else a

    def history(self) -> list[Turn]:
        return [Turn(e["source_lang"], e["target_lang"], e["source_text"], e["translation"]) for e in self.transcript]

    async def _speaker(self) -> None:
        """Speaks interpretations in order, while the worker already recognizes the next utterance."""
        while True:
            item = await self._speech.get()
            if item is None:
                return
            try:
                await self.speak(*item)
            except Exception as exc:
                await self._emit({"type": "error", "message": f"Speaking failed: {exc}"})

    async def _worker(self) -> None:
        speaker = asyncio.create_task(self._speaker())
        self._tasks.append(speaker)
        while True:
            audio = await self._utterances.get()
            if audio is None:
                await self._speech.put(None)
                await asyncio.wait([speaker], timeout=120)
                return
            try:
                await self._emit({
                    "type": "processing", "seconds": round(len(audio) / 16000, 1),
                    "waiting": self._utterances.qsize(),
                })
                await self.process_utterance(audio)
            except Exception as exc:
                await self._emit({"type": "error", "message": f"Interpretation failed: {exc}"})

    async def process_utterance(self, audio: np.ndarray) -> dict | None:
        started = time.perf_counter()
        heard = await self.services.transcriber.transcribe(audio, self.request.languages)
        stt_seconds = time.perf_counter() - started
        log.info("STT %.1fs audio -> %.1fs [%s] %r", len(audio) / 16000, stt_seconds, heard.language, heard.text)
        if not heard.text:
            await self._emit({"type": "processed"})
            return None
        await self._emit({"type": "heard", "language": heard.language, "text": heard.text})
        target = self._other(heard.language)
        result = await self.services.get_interpreter().interpret(
            heard.text, heard.language, target, self.history(), self.request.briefing
        )
        log.info("Interpretation %.1fs -> %r", time.perf_counter() - started - stt_seconds, result.translation)
        if not result.translation:
            await self._emit({"type": "processed"})
            return None
        elapsed = time.monotonic() - self._t0
        entry = {
            "time": f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}",
            "source_lang": heard.language,
            "source_text": heard.text,
            "target_lang": target,
            "translation": result.translation,
            "latency_seconds": round(time.perf_counter() - started, 2),
            "usage": {
                "cache_read_input_tokens": result.cache_read_input_tokens,
                "cache_creation_input_tokens": result.cache_creation_input_tokens,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            },
        }
        self.transcript.append(entry)
        await self._emit({"type": "transcript", **entry})
        await self._speech.put((result.translation, target))
        return entry
