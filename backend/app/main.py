"""FastAPI server for the AI interpreter staff.

App-facing API:
  POST /api/meetings                    join a Zoom/Meet meeting and start interpreting
  GET  /api/meetings/{id}               status
  GET  /api/meetings/{id}/transcript    interpreted utterances so far
  POST /api/meetings/{id}/interpret-now manual "interpret now" signal
  POST /api/meetings/{id}/end           leave, write bilingual minutes, return them
  GET  /api/meetings/{id}/minutes       saved minutes
  WS   /api/meetings/{id}/events        live status / transcript / minutes events
Meeting page (internal):
  WS   /bridge/{id}                     media bridge injected into the meeting page
Utilities: /health, /api/characters, /api/glossary, /api/interpret (text), /api/tts.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Annotated, Literal

import anthropic
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from . import config, local_settings
from .glossary import DOMAIN_ORDER, load_glossary
from .interpreter import InterpretationRefused, MissingCredentials
from .meeting import MeetingRequest, MeetingSession, Services
from .stt import Transcriber
from .tts import synthesize
from .voices import CHARACTERS, PROSODY, VOICES, Character, Language

app = FastAPI(title="ULTIIVS Interpreter Staff", version="0.2.0")
# The mobile app's WebView UI calls this API from a local (file://) origin.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

local_settings.apply(local_settings.load())
services = Services()
meetings: dict[str, MeetingSession] = {}


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    if config.API_TOKEN and authorization != f"Bearer {config.API_TOKEN}":
        raise HTTPException(401, "Invalid or missing API token")


Auth = Depends(require_token)


def get_meeting(meeting_id: str) -> MeetingSession:
    meeting = meetings.get(meeting_id)
    if meeting is None:
        raise HTTPException(404, "Meeting not found")
    return meeting


# ---- schemas -----------------------------------------------------------------
class JoinRequest(BaseModel):
    meeting_url: str = Field(description="Zoom or Google Meet join link")
    languages: list[Language] = Field(min_length=2, max_length=2, description="The two meeting languages")
    character: Character = "female"
    briefing: str = Field(default="", max_length=20000, description="Pre-meeting briefing")
    display_name: str = config.BOT_DISPLAY_NAME
    passcode: str | None = None
    callback_url: str | None = Field(default=None, description="App endpoint that receives the minutes")

    @field_validator("meeting_url")
    @classmethod
    def _url(cls, value: str) -> str:
        if not value.startswith(("https://", "http://")):
            raise ValueError("meeting_url must be an http(s) URL")
        return value

    @model_validator(mode="after")
    def _distinct(self) -> "JoinRequest":
        if self.languages[0] == self.languages[1]:
            raise ValueError("languages must be two different languages")
        return self


class InterpretRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    source_lang: Language
    target_lang: Language
    character: Character = "female"
    briefing: str = ""
    include_audio: bool = True

    @model_validator(mode="after")
    def _different_languages(self) -> "InterpretRequest":
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must differ")
        return self


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: Language
    character: Character = "female"


# ---- meetings ----------------------------------------------------------------
@app.post("/api/meetings", status_code=202, dependencies=[Auth])
async def join_meeting(body: JoinRequest) -> dict:
    active = [m for m in meetings.values() if m.status not in ("ended", "failed")]
    if active:
        # One Chrome profile can only run one browser at a time.
        raise HTTPException(409, f"Interpreter is busy in meeting {active[0].id}")
    meeting = MeetingSession(
        MeetingRequest(
            meeting_url=body.meeting_url,
            languages=(body.languages[0], body.languages[1]),
            character=body.character,
            briefing=body.briefing,
            display_name=body.display_name,
            passcode=body.passcode,
            callback_url=body.callback_url,
        ),
        services,
    )
    meetings[meeting.id] = meeting
    await meeting.start()
    return meeting.summary()


@app.get("/api/meetings/{meeting_id}", dependencies=[Auth])
async def meeting_status(meeting_id: str) -> dict:
    return get_meeting(meeting_id).summary()


@app.get("/api/meetings/{meeting_id}/transcript", dependencies=[Auth])
async def meeting_transcript(meeting_id: str) -> dict:
    meeting = get_meeting(meeting_id)
    return {"meeting_id": meeting.id, "transcript": meeting.transcript}


@app.post("/api/meetings/{meeting_id}/interpret-now", dependencies=[Auth])
async def interpret_now(meeting_id: str) -> dict:
    meeting = get_meeting(meeting_id)
    if meeting.status != "live":
        raise HTTPException(409, f"Meeting is {meeting.status}")
    return {"queued": await meeting.manual_interpret()}


@app.post("/api/meetings/{meeting_id}/end", dependencies=[Auth])
async def end_meeting(meeting_id: str) -> dict:
    return await get_meeting(meeting_id).end()


@app.get("/api/meetings/{meeting_id}/minutes", dependencies=[Auth])
async def meeting_minutes(meeting_id: str) -> dict:
    meeting = meetings.get(meeting_id)
    if meeting is not None and meeting.minutes is not None:
        return meeting.minutes
    path = config.MINUTES_DIR / f"{Path(meeting_id).name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    raise HTTPException(404, "Minutes not available yet")


@app.websocket("/api/meetings/{meeting_id}/events")
async def meeting_events(ws: WebSocket, meeting_id: str, token: str | None = None) -> None:
    if config.API_TOKEN and token != config.API_TOKEN:
        await ws.close(code=4401)
        return
    meeting = meetings.get(meeting_id)
    if meeting is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    queue = meeting.subscribe()
    try:
        while True:
            await ws.send_json(await queue.get())
    except WebSocketDisconnect:
        pass
    finally:
        meeting.unsubscribe(queue)


@app.websocket("/bridge/{meeting_id}")
async def bridge(ws: WebSocket, meeting_id: str) -> None:
    meeting = meetings.get(meeting_id)
    if meeting is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    await meeting.attach_bridge(ws)
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await meeting.on_bridge_binary(message["bytes"])
            elif message.get("text") is not None:
                await meeting.on_bridge_text(message["text"], ws)
    except WebSocketDisconnect:
        pass
    finally:
        meeting.detach_bridge(ws)


# ---- utilities ---------------------------------------------------------------
# ---- UI and local settings (desktop program) --------------------------------------
@app.get("/", include_in_schema=False)
async def root() -> Response:
    return RedirectResponse("/app/")


@app.get("/app/", include_in_schema=False)
async def ui() -> Response:
    index = config.UI_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "UI not installed")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})


def require_local(request: Request) -> None:
    """Settings hold the Claude API key: only the PC itself may read or change them."""
    if request.client is None or request.client.host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "Settings can only be changed on the interpreter PC")


class SettingsUpdate(BaseModel):
    anthropic_api_key: str | None = Field(default=None, max_length=500)
    api_token: str | None = Field(default=None, max_length=200)
    stt_speed: Literal["accurate", "fast"] | None = None


def settings_view(request: Request) -> dict:
    port = request.url.port or 80
    return {
        "has_api_key": local_settings.has_api_key(),
        "has_api_token": bool(config.API_TOKEN),
        "phone_urls": [f"http://{ip}:{port}" for ip in local_settings.lan_addresses()],
        "data_dir": str(config.DATA_DIR),
        "stt_speed": stt_speed(),
    }


def stt_speed() -> str:
    speed = os.environ.get("INTERPRETER_STT_SPEED", "accurate")
    return speed if speed in config.STT_MODELS else "accurate"


def apply_stt_speed() -> None:
    model = config.STT_MODELS[stt_speed()]
    if services.transcriber.model_size != model:
        services.transcriber = Transcriber(model)


@app.get("/api/settings", dependencies=[Depends(require_local)])
async def get_settings(request: Request) -> dict:
    return settings_view(request)


@app.post("/api/settings", dependencies=[Depends(require_local)])
async def update_settings(body: SettingsUpdate, request: Request) -> dict:
    if body.stt_speed and any(m.status not in ("ended", "failed") for m in meetings.values()):
        raise HTTPException(409, "Change the recognition mode between meetings")
    local_settings.save(body.model_dump(exclude_none=True))
    apply_stt_speed()
    # Rebuild the Claude clients so a new key takes effect without a restart.
    services.interpreter = None
    services.minutes_writer = None
    return settings_view(request)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/api/characters")
async def characters() -> dict:
    return {
        key: {**info, "voices": VOICES[key], "prosody": PROSODY[key].__dict__}
        for key, info in CHARACTERS.items()
    }


@app.get("/api/glossary")
async def glossary() -> dict:
    domains = load_glossary()
    return {key: domains[key] for key in DOMAIN_ORDER}


@app.post("/api/interpret", dependencies=[Auth])
async def interpret(body: InterpretRequest) -> dict:
    """Interpret a single text utterance (useful for testing the engine without a meeting)."""
    try:
        result = await services.get_interpreter().interpret(
            body.text, body.source_lang, body.target_lang, briefing=body.briefing
        )
    except InterpretationRefused as exc:
        raise HTTPException(422, f"Interpretation declined: {exc}") from exc
    except MissingCredentials as exc:
        raise HTTPException(503, "Neither ANTHROPIC_API_KEY nor INTERPRETER_ANTHROPIC_API_KEY is set on the server") from exc
    except anthropic.AuthenticationError as exc:
        raise HTTPException(503, "Claude API credentials are invalid") from exc
    except anthropic.NotFoundError as exc:
        raise HTTPException(502, f"Claude model not found: {config.INTERPRET_MODEL}") from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(429, "Claude API rate limit reached, retry shortly") from exc
    except anthropic.APIStatusError as exc:
        raise HTTPException(502, f"Claude API error ({exc.status_code})") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(502, "Could not reach the Claude API") from exc

    payload: dict = {
        "translation": result.translation,
        "source_lang": body.source_lang,
        "target_lang": body.target_lang,
        "usage": {
            "model": result.model,
            "input_tokens": result.input_tokens,
            "cache_creation_input_tokens": result.cache_creation_input_tokens,
            "cache_read_input_tokens": result.cache_read_input_tokens,
            "output_tokens": result.output_tokens,
        },
    }
    if body.include_audio and result.translation:
        try:
            audio = await synthesize(result.translation, body.character, body.target_lang)
            payload["audio_mp3_base64"] = base64.b64encode(audio).decode("ascii")
        except Exception as exc:  # TTS failure should not lose the translation
            payload["audio_error"] = str(exc)
    return payload


@app.post("/api/tts", dependencies=[Auth])
async def tts(body: TTSRequest) -> Response:
    try:
        audio = await synthesize(body.text, body.character, body.language)
    except Exception as exc:
        raise HTTPException(502, f"TTS failed: {exc}") from exc
    return Response(content=audio, media_type="audio/mpeg")


apply_stt_speed()
