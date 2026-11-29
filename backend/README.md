# Interpreter backend

FastAPI server for consecutive interpretation between Korean, Indonesian and English.

Each utterance goes through three steps: the source text is interpreted by the Claude API, using the IT, AI, trade and concert glossaries and prompt caching, and the result is spoken with edge-tts in the male or female interpreter's voice.

## Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # required for /api/interpret
uvicorn app.main:app --reload --port 8000
```

Interactive API docs: http://localhost:8000/docs

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/api/characters` | Male/female characters, avatars and voices |
| GET | `/api/glossary?domain=it` | Glossary terms (`it`, `ai`, `trade`, `concert`) |
| POST | `/api/sessions` | Start a session (`{"domain": "trade"}`) whose turns are kept as context |
| DELETE | `/api/sessions/{id}` | End a session |
| POST | `/api/interpret` | Interpret text; returns the translation, cache usage and base64 MP3 audio |
| POST | `/api/tts` | Speak text directly; returns `audio/mpeg` |

Example:

```bash
curl -X POST localhost:8000/api/interpret -H 'content-type: application/json' \
  -d '{"text":"리허설은 오후 3시에 시작합니다.","source_lang":"ko","target_lang":"id","domain":"concert","character":"female"}'
```

## Prompt caching

The system prompt contains the interpreter instructions and the full glossary for all four domains. It is identical on every request and carries `cache_control`, so after the first call it is read from the cache. The domain, language pair, session history and utterance go in the user message after the cached prefix, which means switching domains or languages does not break the cache. Each `/api/interpret` response reports `cache_read_input_tokens` so you can confirm cache hits.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | (none) | Claude API key |
| `INTERPRETER_ANTHROPIC_API_KEY` | (none) | Used when `ANTHROPIC_API_KEY` is unset (e.g. Claude Code cloud sessions, which strip that name) |
| `INTERPRETER_ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | Claude API endpoint; `ANTHROPIC_BASE_URL` is deliberately ignored |
| `INTERPRETER_MODEL` | `claude-opus-5-5` | Claude model |
| `INTERPRETER_EFFORT` | `low` | `low`/`medium`/`high` (higher is slower and more thorough) |
| `HTTPS_PROXY` | (none) | Passed to edge-tts, which ignores proxy variables on its own |

Requests opt into server-side refusal fallbacks (`fallbacks: "default"`). If the model declines an utterance, the API retries it on a fallback model within the same call.

## Tests

```bash
pytest -q
```

The tests replace the Claude client and edge-tts with fakes, so they need no key or network access.

## Voice samples

`python scripts/generate_voice_samples.py` (run from the repository root) writes `assets/voices/{male,female}_{ko,id,en}.mp3`.
