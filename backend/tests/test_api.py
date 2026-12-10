"""Offline unit tests: Claude, edge-tts and the meeting bot are replaced with fakes."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.glossary import load_glossary, recognition_hints
from app.interpreter import SYSTEM_PROMPT, Interpreter, system_blocks
from app.minutes import ActionItem, Bilingual, Minutes, MinutesWriter, save_minutes
from app.segmenter import UtteranceSegmenter

SR = 16000


def speech(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.random.default_rng(0).normal(0, 0.0005, int(seconds * SR)).astype(np.float32)


def feed_chunks(seg: UtteranceSegmenter, audio: np.ndarray, chunk: float = 0.1) -> list[np.ndarray]:
    out = []
    step = int(chunk * SR)
    for i in range(0, len(audio), step):
        out += seg.feed(audio[i : i + step])
    return out


# ---- segmenter ----------------------------------------------------------------
def test_utterance_ends_only_after_1_8s_of_silence():
    seg = UtteranceSegmenter(silence_seconds=1.8)
    assert feed_chunks(seg, np.concatenate([silence(1.0), speech(1.5), silence(1.5)])) == []
    assert seg.in_speech
    done = feed_chunks(seg, silence(0.5))
    assert len(done) == 1
    # 1.5 s speech + pre-roll + 0.3 s kept tail
    assert 1.6 < len(done[0]) / SR < 2.4


def test_short_pause_does_not_split_an_utterance():
    seg = UtteranceSegmenter(silence_seconds=1.8)
    audio = np.concatenate([silence(0.5), speech(1.0), silence(1.0), speech(1.0), silence(2.0)])
    done = feed_chunks(seg, audio)
    assert len(done) == 1
    assert len(done[0]) / SR > 3.0


def test_manual_flush_and_suspend():
    seg = UtteranceSegmenter()
    feed_chunks(seg, np.concatenate([silence(0.3), speech(1.0)]))
    flushed = seg.flush()
    assert flushed is not None and len(flushed) / SR >= 1.0
    assert seg.flush() is None
    seg.suspend()  # interpreter speaking: input is ignored
    assert feed_chunks(seg, np.concatenate([speech(2.0), silence(2.0)])) == []
    seg.resume()
    assert len(feed_chunks(seg, np.concatenate([speech(1.0), silence(2.0)]))) == 1


def test_noise_and_clicks_are_not_utterances():
    seg = UtteranceSegmenter()
    assert feed_chunks(seg, np.concatenate([silence(1.0), speech(0.15), silence(2.5)])) == []


# ---- glossary / prompt caching --------------------------------------------------
def test_glossary_has_three_domains():
    domains = load_glossary()
    assert set(domains) == {"it_ai", "trade", "concert"}
    assert domains["concert"]["name"]["ko"] == "콘서트·공연"
    assert "신용장" in SYSTEM_PROMPT and "lightstick" in SYSTEM_PROMPT
    assert "신용장" in recognition_hints("ko")


def test_system_prompt_caches_static_part_and_briefing_separately():
    a = system_blocks("PT Maju 와 수출 계약 협상")
    b = system_blocks("Konser BTS di Jakarta")
    assert a[0] == b[0]  # shared across meetings
    assert a[0]["cache_control"] == {"type": "ephemeral"}
    assert a[1]["cache_control"] == {"type": "ephemeral"}
    assert "PT Maju" in a[1]["text"]
    assert len(system_blocks("")) == 1


class FakeMessages:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn", stop_details=None, model=kwargs["model"],
            content=[SimpleNamespace(type="text", text=" Selamat pagi. ")],
            usage=SimpleNamespace(input_tokens=30, cache_creation_input_tokens=0,
                                  cache_read_input_tokens=2600, output_tokens=6),
        )

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        b = lambda x: Bilingual(first=x, second=x + " (id)")  # noqa: E731
        return SimpleNamespace(
            stop_reason="end_turn",
            parsed_output=Minutes(
                title=b("수출 계약 협의"), summary=b("단가와 납기를 합의함."),
                key_points=[b("단가 논의")], agreed_terms=[b("FOB 부산, 단가 12달러")],
                action_items=[ActionItem(task=b("견적서 송부"), owner="김 과장", due="금요일")],
                open_issues=[],
            ),
        )


@pytest.fixture
def fake_claude():
    messages = FakeMessages()
    client = SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))
    main.services.interpreter = Interpreter(client=client)
    main.services.minutes_writer = MinutesWriter(client=client)
    yield messages
    main.services.interpreter = None
    main.services.minutes_writer = None


def test_interpret_uses_haiku_with_cached_system(fake_claude, monkeypatch):
    async def fake_tts(text, character, language):
        return b"ID3"

    monkeypatch.setattr(main, "synthesize", fake_tts)
    r = TestClient(main.app).post(
        "/api/interpret",
        json={"text": "좋은 아침입니다.", "source_lang": "ko", "target_lang": "id", "briefing": "무역 상담"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["translation"] == "Selamat pagi."
    call = fake_claude.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert [blk["cache_control"] for blk in call["system"]] == [{"type": "ephemeral"}] * 2


def test_minutes_are_bilingual_and_saved(fake_claude, tmp_path):
    writer = main.services.get_minutes_writer()
    transcript = [{"time": "00:05", "source_lang": "ko", "source_text": "단가는 12달러입니다.",
                   "target_lang": "id", "translation": "Harganya 12 dolar."}]
    minutes = asyncio.run(writer.write(("ko", "id"), transcript, "PT Maju 수출 상담"))
    call = fake_claude.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["fallbacks"] == "default"
    assert '"first" = Korean, "second" = Indonesian' in call["messages"][0]["content"]
    saved = save_minutes("m1", minutes, ("ko", "id"), {"meeting_url": "https://x"}, transcript, tmp_path)
    data = json.loads((tmp_path / "m1.json").read_text(encoding="utf-8"))
    assert data["minutes"]["action_items"][0]["owner"] == "김 과장"
    md = (tmp_path / "m1.md").read_text(encoding="utf-8")
    assert "FOB 부산" in md and "견적서 송부" in md
    assert saved["markdown"].endswith("m1.md")


# ---- meeting API validation --------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [
        {"meeting_url": "https://meet.google.com/abc", "languages": ["ko", "ko"]},
        {"meeting_url": "https://meet.google.com/abc", "languages": ["ko", "id", "en"]},
        {"meeting_url": "https://meet.google.com/abc", "languages": ["ko", "jp"]},
        {"meeting_url": "meet.google.com/abc", "languages": ["ko", "id"]},
        {"meeting_url": "https://meet.google.com/abc", "languages": ["ko", "id"], "character": "robot"},
    ],
)
def test_join_rejects_invalid_requests(body):
    assert TestClient(main.app).post("/api/meetings", json=body).status_code == 422


def test_unknown_meeting_404():
    client = TestClient(main.app)
    assert client.get("/api/meetings/nope").status_code == 404
    assert client.post("/api/meetings/nope/end").status_code == 404


def test_zoom_url_rewritten_to_web_client():
    from app.meeting_bot import detect_platform, zoom_web_client_url

    assert detect_platform("https://us02web.zoom.us/j/81234567890?pwd=abc") == "zoom"
    assert detect_platform("https://meet.google.com/abc-defg-hij") == "meet"
    assert (
        zoom_web_client_url("https://us02web.zoom.us/j/81234567890?pwd=abc")
        == "https://app.zoom.us/wc/join/81234567890?pwd=abc"
    )


def test_commentary_is_never_spoken():
    from app.interpreter import looks_like_interpretation, strip_commentary

    src = "대기를 또 가볍게"
    analysis = '"대기를 또 가볍게" is a fragment from speech recognition. "대기" here most plausibly is ' * 3
    assert not looks_like_interpretation(src, analysis, "id")
    assert not looks_like_interpretation(src, "대기를 또 가볍게 대기를 또 가볍게", "id")
    assert looks_like_interpretation(src, "Tunggu sebentar lagi", "id")
    noted = 'Tunggu sebentar.\n\nHmm, wait. The source "대기를 또 가볍게" is a fragment.'
    assert strip_commentary(src, noted) == "Tunggu sebentar."
    assert strip_commentary("x", "Satu.\n\nDua.") == "Satu.\n\nDua."
