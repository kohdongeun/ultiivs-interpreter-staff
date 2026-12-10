"""End-to-end meeting test against a simulated WebRTC meeting page.

Runs the real pipeline - Playwright + Chromium, media bridge, faster-whisper,
edge-tts, avatar video - with Claude replaced by fakes. Slow (about a minute)
and needs network access for edge-tts and the Whisper model, so it only runs
with RUN_E2E=1:

    RUN_E2E=1 CHROME_EXECUTABLE=/path/to/chrome pytest tests/test_meeting_e2e.py -s

Add E2E_REAL_CLAUDE=1 to use the real Claude interpreter and minutes writer
instead of fakes (needs an API key; costs a few cents).
"""

import json
import os
import shutil
import socket
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_E2E") != "1", reason="set RUN_E2E=1")

HERE = Path(__file__).parent
REPO = HERE.parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeInterpreter:
    def __init__(self):
        self.calls = []

    async def interpret(self, text, source_lang, target_lang, history=None, briefing=None, domain_hint=None):
        self.calls.append((text, source_lang, target_lang, briefing))
        return SimpleNamespace(
            translation="Selamat pagi, saya penerjemah untuk rapat hari ini.",
            model="fake", input_tokens=1, cache_creation_input_tokens=0,
            cache_read_input_tokens=0, output_tokens=1,
        )


class FakeMinutesWriter:
    async def write(self, languages, transcript, briefing):
        from app.minutes import Bilingual, Minutes

        b = lambda x: Bilingual(first=x, second=x)  # noqa: E731
        return Minutes(title=b("Test"), summary=b(transcript[0]["source_text"]), key_points=[],
                       agreed_terms=[], action_items=[], open_issues=[])


def test_meeting_end_to_end(tmp_path):
    api_port, page_port = free_port(), free_port()
    os.environ.update(
        BRIDGE_BASE_URL=f"ws://127.0.0.1:{api_port}", BOT_HEADLESS="1",
        INTERPRETER_DATA_DIR=str(tmp_path), SILENCE_SECONDS="1.8",
    )
    import importlib

    from app import config

    importlib.reload(config)
    from app import main, meeting, meeting_bot

    importlib.reload(meeting_bot)
    importlib.reload(meeting)
    importlib.reload(main)

    real_claude = os.environ.get("E2E_REAL_CLAUDE") == "1"
    fake = FakeInterpreter()
    if not real_claude:
        main.services.interpreter = fake
        main.services.minutes_writer = FakeMinutesWriter()

    # Serve the fake meeting page and collect its reports.
    site = tmp_path / "site"
    site.mkdir()
    shutil.copy(HERE / "fake_meeting" / "meeting.html", site / "meeting.html")
    shutil.copy(REPO / "assets" / "samples" / "male_ko.mp3", site / "speaker.mp3")
    reports: list[dict] = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(site), **k)

        def do_POST(self):
            reports.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", page_port), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    import uvicorn

    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=api_port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)

    from fastapi.testclient import TestClient  # noqa: F401  (httpx below talks to the real server)
    import httpx

    api = httpx.Client(base_url=f"http://127.0.0.1:{api_port}", timeout=180)
    try:
        r = api.post("/api/meetings", json={
            "meeting_url": f"http://127.0.0.1:{page_port}/meeting.html",
            "languages": ["ko", "id"], "character": "male",
            "briefing": "PT Maju 와의 수출 상담",
        })
        assert r.status_code == 202, r.text
        mid = r.json()["meeting_id"]

        deadline = time.time() + 150
        while time.time() < deadline:
            status = api.get(f"/api/meetings/{mid}").json()
            assert status["status"] != "failed", status
            if status["utterances"] >= 1:
                break
            time.sleep(1)
        transcript = api.get(f"/api/meetings/{mid}/transcript").json()["transcript"]
        print("\nTRANSCRIPT", json.dumps(transcript, ensure_ascii=False, indent=1))
        assert len(transcript) == 1, transcript
        entry = transcript[0]
        assert entry["source_lang"] == "ko" and entry["target_lang"] == "id"
        assert "통역" in entry["source_text"]
        if real_claude:
            assert entry["usage"]["output_tokens"] > 0
            assert "penerjemah" in entry["translation"].lower()  # "interpreter" in Indonesian
        else:
            assert fake.calls[0][3] == "PT Maju 와의 수출 상담"

        # Let the interpretation play out (with the echo path live) and confirm
        # the bot's own Indonesian voice was not picked up as a new utterance.
        time.sleep(12)
        assert api.get(f"/api/meetings/{mid}").json()["utterances"] == 1

        stats = [x for x in reports if x.get("event") == "stats"]
        last = stats[-1]
        print("PAGE STATS", last)
        assert last["videoTracks"] == 1 and last["audioTracks"] == 1
        assert last["framesDrawn"] > 50  # avatar video reached the meeting
        assert last["greetings"] >= 3  # two greetings + the interpretation were played

        minutes = api.post(f"/api/meetings/{mid}/end").json()
        print("MINUTES", json.dumps(minutes.get("minutes"), ensure_ascii=False, indent=1))
        if real_claude:
            assert minutes["minutes"]["summary"]["first"] and minutes["minutes"]["summary"]["second"]
        else:
            assert minutes["minutes"]["summary"]["first"] == entry["source_text"]
        assert Path(minutes["files"]["markdown"]).exists()
        assert api.get(f"/api/meetings/{mid}").json()["status"] == "ended"
    finally:
        server.should_exit = True
        http.shutdown()
