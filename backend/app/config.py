"""Server settings, all overridable with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DATA_DIR = Path(os.environ.get("INTERPRETER_DATA_DIR", BACKEND_DIR / "data"))
MINUTES_DIR = DATA_DIR / "minutes"
CHROME_PROFILE_DIR = Path(os.environ.get("CHROME_PROFILE_DIR", DATA_DIR / "chrome-profile"))

# Claude API credentials. INTERPRETER_ANTHROPIC_API_KEY takes precedence over the SDK's usual
# ANTHROPIC_API_KEY (some hosts, e.g. Claude Code cloud sessions, reserve that variable). When it
# is used, requests go to the public API unless INTERPRETER_ANTHROPIC_BASE_URL says otherwise.
ANTHROPIC_API_KEY = os.environ.get("INTERPRETER_ANTHROPIC_API_KEY") or None
ANTHROPIC_BASE_URL = os.environ.get("INTERPRETER_ANTHROPIC_BASE_URL") or (
    "https://api.anthropic.com" if ANTHROPIC_API_KEY else None
)


def anthropic_client():
    import anthropic

    if ANTHROPIC_API_KEY:
        return anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY, base_url=ANTHROPIC_BASE_URL)
    return anthropic.AsyncAnthropic()  # ANTHROPIC_API_KEY or another SDK credential


# Claude models. Claude 3.5 Haiku / 3.5 Sonnet are retired; these are their current successors.
INTERPRET_MODEL = os.environ.get("INTERPRET_MODEL", "claude-haiku-5-5")
INTERPRET_EFFORT = os.environ.get("INTERPRET_EFFORT", "low")
MINUTES_MODEL = os.environ.get("MINUTES_MODEL", "claude-sonnet-5-5")
MINUTES_EFFORT = os.environ.get("MINUTES_EFFORT", "high")

# Speech recognition (faster-whisper).
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")

# End of utterance: this much silence after speech triggers interpretation.
SILENCE_SECONDS = float(os.environ.get("SILENCE_SECONDS", "1.8"))
# Extra time capture stays blocked after the avatar finishes speaking (echo tail).
ECHO_TAIL_SECONDS = float(os.environ.get("ECHO_TAIL_SECONDS", "0.5"))

# Meeting bot.
BOT_DISPLAY_NAME = os.environ.get("BOT_DISPLAY_NAME", "AI Interpreter")
# Address the meeting page uses to reach this server's bridge WebSocket.
BRIDGE_BASE_URL = os.environ.get("BRIDGE_BASE_URL", "ws://127.0.0.1:8000")
CHROME_EXECUTABLE = os.environ.get("CHROME_EXECUTABLE") or None
CHROME_CHANNEL = os.environ.get("CHROME_CHANNEL") or None  # e.g. "chrome" for installed Chrome
HEADLESS = os.environ.get("BOT_HEADLESS", "0") == "1"
ADMIT_TIMEOUT_SECONDS = float(os.environ.get("ADMIT_TIMEOUT_SECONDS", "300"))

# Avatar video sent into the meeting.
VIDEO_FPS = int(os.environ.get("VIDEO_FPS", "15"))
VIDEO_JPEG_QUALITY = int(os.environ.get("VIDEO_JPEG_QUALITY", "80"))

# Optional shared secret for the app-facing API (Authorization: Bearer <token>).
API_TOKEN = os.environ.get("INTERPRETER_API_TOKEN") or None
