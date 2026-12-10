# AI interpreter staff server

FastAPI server that sends an AI interpreter into Zoom or Google Meet meetings, interprets consecutively between two of Korean, Indonesian and English, and writes bilingual minutes when the meeting ends.

```
Mobile app ── POST /api/meetings ─▶ server ── Playwright (dedicated Chrome profile) ─▶ Zoom / Meet
                                     ▲  │                         │
     WS /api/meetings/{id}/events ◀──┘  └── WS /bridge/{id} ◀──▶ media bridge in the meeting page
                                           avatar video + voice out │ participants' audio in
```

## How it works

1. **Joining the meeting.** The app sends the meeting link, the two languages, the avatar (male/female) and a briefing. The server opens Chrome with a dedicated profile (`data/chrome-profile`) and joins:
   - Zoom is joined through the web client (`/j/<id>` links are rewritten to `app.zoom.us/wc/join/<id>`).
   - Google Meet is joined as a guest via "Ask to join" or "Join now".
   - Before the meeting page loads, a media bridge (`app/media_bridge.js`) is injected. The meeting sees the **avatar video** as the camera and the **interpreter voice** as the microphone, so no OBS or virtual devices are needed.
   - Once admitted, the interpreter greets the meeting in both languages.
2. **Consecutive interpretation.** The bridge captures the other participants' audio (WebRTC tracks, plus audio the page plays through Web Audio) and streams it to the server at 16 kHz.
   - An utterance ends after **1.8 s of silence**, or immediately when the app calls `interpret-now`.
   - **faster-whisper** transcribes it, choosing between the two meeting languages only.
   - **Claude Haiku** interprets it into the other language, using prompt caching (see below).
   - **edge-tts** speaks the result in the character's voice, and the avatar's mouth moves with the speech.
   - **Echo prevention:** capture is blocked while the interpreter speaks, plus a 0.5 s tail. It is blocked in the page and again on the server, so the interpreter never transcribes itself.
3. **Ending the meeting.** `POST /api/meetings/{id}/end` interprets any remaining speech, says goodbye and leaves the meeting.
   - **Claude Sonnet** then writes **bilingual minutes**: title, summary, key points, agreed terms, action items (owner and due date) and open issues, each in both meeting languages.
   - The minutes are saved to `data/minutes/<id>.json` and `.md`.
   - They are returned in the response, pushed on the events WebSocket and POSTed to `callback_url` if the app gave one.

### Models

Claude 3.5 Haiku and Claude 3.5 Sonnet are retired, and API calls to them fail. The server uses their current successors instead:

| Task | Model | Variable |
|---|---|---|
| Interpretation | `claude-haiku-5-5` (effort `low` for speed) | `INTERPRET_MODEL`, `INTERPRET_EFFORT` |
| Minutes | `claude-sonnet-5-5` (effort `high`, structured output, refusal fallback) | `MINUTES_MODEL`, `MINUTES_EFFORT` |

### Prompt caching

The interpreter's system prompt has two cached blocks:

1. **Instructions and the full glossary.** These are identical for every meeting, so the cache is shared across meetings.
2. **The meeting briefing.** This is fixed for one meeting, so it is cached per meeting.

The language direction, recent context and the utterance go after both blocks. Each transcript entry records `cache_read_input_tokens` so you can confirm cache hits.

### Glossary

`app/glossary.json` holds three domains, with each term in Korean, Indonesian and English and an optional note:

- `it_ai`: IT·AI (40 terms)
- `trade`: trade (20 terms)
- `concert`: concerts and live shows (20 terms)

Edit the file and restart the server to apply changes.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/meetings` | Join and start interpreting (returns `meeting_id`, 202) |
| GET | `/api/meetings/{id}` | Status: `launching` → `lobby` → `waiting` → `live` → `ending` → `ended` (or `failed`) |
| GET | `/api/meetings/{id}/transcript` | Interpreted utterances so far |
| POST | `/api/meetings/{id}/interpret-now` | Manual "interpret now" signal |
| POST | `/api/meetings/{id}/end` | Leave the meeting and return the bilingual minutes |
| GET | `/api/meetings/{id}/minutes` | Saved minutes |
| WS | `/api/meetings/{id}/events` | Live events: `status`, `heard`, `transcript`, `minutes`, `error` |
| POST | `/api/interpret` | Interpret one text utterance (for testing without a meeting) |
| POST | `/api/tts` | Speak text in a character's voice (MP3) |
| GET | `/api/characters`, `/api/glossary`, `/health` | Info |

Join request:

```json
{
  "meeting_url": "https://us02web.zoom.us/j/81234567890?pwd=...",
  "languages": ["ko", "id"],
  "character": "female",
  "briefing": "PT Maju Jaya와 2분기 수출 계약 협상. 참석: 김민수 과장(당사), Budi Santoso(구매 담당). 품목: 스마트 센서 SX-200.",
  "display_name": "AI 통역사",
  "callback_url": "https://your-app.example.com/hooks/minutes"
}
```

When `INTERPRETER_API_TOKEN` is set, app calls must send `Authorization: Bearer <token>`. The events WebSocket takes the token as `?token=<token>` instead.

## Run

```bash
pip install -r requirements.txt
playwright install chrome        # or set CHROME_EXECUTABLE to an existing Chrome/Chromium
export ANTHROPIC_API_KEY=sk-ant-...   # or INTERPRETER_ANTHROPIC_API_KEY where ANTHROPIC_API_KEY is reserved (e.g. Claude Code cloud sessions)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **One-time profile setup:** Run the bot once with `BOT_HEADLESS=0` and sign in to Google in the bot's Chrome window if your Meet meetings require a signed-in account. The profile in `data/chrome-profile` keeps the login.
- **One meeting at a time:** One Chrome profile serves one meeting at a time, so the server returns 409 while it is busy.
- **Server deployment:** The bot runs headful by default, because meeting sites often reject headless browsers. On a Linux server, run it under Xvfb (`xvfb-run uvicorn ...`). Set `BRIDGE_BASE_URL` if the meeting page must reach the server at an address other than `ws://127.0.0.1:8000`.

Main settings, all in `app/config.py`:

- `INTERPRETER_ANTHROPIC_API_KEY`: used when `ANTHROPIC_API_KEY` is unset (Claude Code cloud sessions do not pass `ANTHROPIC_API_KEY` through)
- `INTERPRETER_ANTHROPIC_BASE_URL` (default `https://api.anthropic.com`): Claude API endpoint; `ANTHROPIC_BASE_URL` is deliberately ignored
- `SILENCE_SECONDS` (default 1.8): silence that ends an utterance
- `ECHO_TAIL_SECONDS` (default 0.5): extra time capture stays blocked after speech
- `WHISPER_MODEL` (default `small`): use `medium` or `large-v3` with a GPU for better accuracy; `WHISPER_DEVICE` and `WHISPER_COMPUTE_TYPE` choose the device
- `VIDEO_FPS` (default 15): avatar frame rate
- `ADMIT_TIMEOUT_SECONDS` (default 300): how long to wait for the host to admit the bot

## Tests

```bash
pytest -q          # unit tests: no network, no API key
RUN_E2E=1 CHROME_EXECUTABLE=/path/to/chrome pytest tests/test_meeting_e2e.py -s
RUN_E2E=1 E2E_REAL_CLAUDE=1 ...   # same, with the real Claude interpreter and minutes (a few cents)
```

The end-to-end test runs the real pipeline against a simulated WebRTC meeting page (`tests/fake_meeting/meeting.html`): Chromium, media bridge, faster-whisper, edge-tts and the avatar video. Only Claude is faked. The test checks four things:

- A participant's Korean speech is recognised and interpreted, and the interpretation is played.
- The interpreter's own voice, fed back as worst-case echo, is **not** transcribed.
- The avatar video reaches the meeting.
- Minutes are saved when the meeting ends.

On a CPU, the time from end of speech to the start of interpretation is about 6 s, mostly Whisper `small`. A GPU brings this to about 1–2 s.

## Voice samples

`python scripts/generate_voice_samples.py` (run from the repository root) writes `assets/samples/{male,female}_{ko,id,en}.mp3`. Prosody is set in `app/voices.py`: male rate -5% and pitch -2Hz; female rate -3% and volume +5%.
