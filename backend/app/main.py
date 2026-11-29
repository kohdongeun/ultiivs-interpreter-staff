"""FastAPI consecutive-interpretation server.

Flow per utterance: source text -> Claude interpretation (glossary-aware,
prompt-cached) -> edge-tts speech in the chosen character's voice.
"""

from __future__ import annotations

import base64
import uuid

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, model_validator

from .glossary import DOMAIN_NAMES, GLOSSARY, Domain
from .interpreter import (
    Interpreter,
    InterpretationRefused,
    MissingCredentials,
    Session,
    Turn,
)
from .tts import synthesize
from .voices import CHARACTERS, VOICES, Character, Language

app = FastAPI(title="ULTIIVS Interpreter Staff", version="0.1.0")

_interpreter: Interpreter | None = None
_sessions: dict[str, Session] = {}


def get_interpreter() -> Interpreter:
    global _interpreter
    if _interpreter is None:
        _interpreter = Interpreter()
    return _interpreter


class SessionCreate(BaseModel):
    domain: Domain = "it"


class InterpretRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    source_lang: Language
    target_lang: Language
    domain: Domain | None = None
    character: Character = "female"
    session_id: str | None = None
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


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/api/characters")
async def characters() -> dict:
    return {
        key: {**info, "voices": VOICES[key]} for key, info in CHARACTERS.items()
    }


@app.get("/api/glossary")
async def glossary(domain: Domain | None = None) -> dict:
    domains = [domain] if domain else list(GLOSSARY)
    return {
        d: {
            "name": DOMAIN_NAMES[d],
            "terms": [
                {"ko": ko, "id": id_, "en": en, "note": note}
                for ko, id_, en, note in GLOSSARY[d]
            ],
        }
        for d in domains
    }


@app.post("/api/sessions")
async def create_session(body: SessionCreate) -> dict:
    session_id = uuid.uuid4().hex
    _sessions[session_id] = Session(domain=body.domain)
    return {"session_id": session_id, "domain": body.domain}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    if _sessions.pop(session_id, None) is None:
        raise HTTPException(404, "Session not found")
    return {"deleted": session_id}


@app.post("/api/interpret")
async def interpret(body: InterpretRequest) -> dict:
    session = None
    if body.session_id:
        session = _sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
    domain = body.domain or (session.domain if session else "it")
    history = session.history if session else []

    try:
        result = await get_interpreter().interpret(
            body.text, body.source_lang, body.target_lang, domain, history
        )
    except InterpretationRefused as exc:
        raise HTTPException(422, f"Interpretation declined: {exc}") from exc
    except MissingCredentials as exc:
        raise HTTPException(503, "Neither ANTHROPIC_API_KEY nor INTERPRETER_ANTHROPIC_API_KEY is set on the server") from exc
    except anthropic.AuthenticationError as exc:
        raise HTTPException(503, "Claude API credentials are missing or invalid") from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(429, "Claude API rate limit reached, retry shortly") from exc
    except anthropic.APIStatusError as exc:
        raise HTTPException(502, f"Claude API error ({exc.status_code})") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(502, "Could not reach the Claude API") from exc

    if session is not None:
        session.history.append(
            Turn(body.source_lang, body.target_lang, body.text, result.translation)
        )

    payload: dict = {
        "translation": result.translation,
        "source_lang": body.source_lang,
        "target_lang": body.target_lang,
        "domain": domain,
        "character": body.character,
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


@app.post("/api/tts")
async def tts(body: TTSRequest) -> Response:
    try:
        audio = await synthesize(body.text, body.character, body.language)
    except Exception as exc:
        raise HTTPException(502, f"TTS failed: {exc}") from exc
    return Response(content=audio, media_type="audio/mpeg")
