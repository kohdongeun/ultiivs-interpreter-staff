"""Offline tests: the Claude client and edge-tts are replaced with fakes."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.interpreter import SYSTEM_PROMPT, Interpreter


class FakeMessages:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            stop_details=None,
            model=kwargs["model"],
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="  Selamat pagi.  "),
            ],
            usage=SimpleNamespace(
                input_tokens=40,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=2500,
                output_tokens=8,
            ),
        )


@pytest.fixture
def fake():
    messages = FakeMessages()
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    main._interpreter = Interpreter(client=client)
    main._sessions.clear()

    async def fake_synthesize(text, character, language):
        return b"ID3fake"

    original = main.synthesize
    main.synthesize = fake_synthesize
    yield messages
    main.synthesize = original
    main._interpreter = None


@pytest.fixture
def api():
    return TestClient(main.app)


def test_interpret_returns_translation_audio_and_cache_usage(fake, api):
    r = api.post(
        "/api/interpret",
        json={"text": "좋은 아침입니다.", "source_lang": "ko", "target_lang": "id", "domain": "trade"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["translation"] == "Selamat pagi."
    assert body["audio_mp3_base64"]
    assert body["usage"]["cache_read_input_tokens"] == 2500

    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["fallbacks"] == "default"
    assert "International Trade" in call["messages"][0]["content"]


def test_system_prompt_is_identical_across_domains_and_languages(fake, api):
    for domain, src, tgt in [("it", "ko", "en"), ("concert", "id", "ko"), ("ai", "en", "id")]:
        api.post(
            "/api/interpret",
            json={"text": "hello", "source_lang": src, "target_lang": tgt, "domain": domain},
        )
    systems = {c["system"][0]["text"] for c in fake.calls}
    assert systems == {SYSTEM_PROMPT}


def test_session_history_is_sent_as_context(fake, api):
    sid = api.post("/api/sessions", json={"domain": "concert"}).json()["session_id"]
    for text in ("리허설 시작합니다.", "사운드 체크 부탁드립니다."):
        api.post(
            "/api/interpret",
            json={"text": text, "source_lang": "ko", "target_lang": "id", "session_id": sid,
                  "include_audio": False},
        )
    second = fake.calls[1]["messages"][0]["content"]
    assert "리허설 시작합니다." in second
    assert "Concerts" in second


def test_same_language_rejected(api):
    r = api.post("/api/interpret", json={"text": "hi", "source_lang": "en", "target_lang": "en"})
    assert r.status_code == 422


def test_glossary_and_characters(api):
    g = api.get("/api/glossary").json()
    assert set(g) == {"it", "ai", "trade", "concert"}
    assert all(len(d["terms"]) == 20 for d in g.values())
    c = api.get("/api/characters").json()
    assert c["male"]["voices"]["ko"] == "ko-KR-InJoonNeural"
    assert c["female"]["voices"]["id"] == "id-ID-GadisNeural"
