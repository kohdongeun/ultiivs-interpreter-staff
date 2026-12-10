"""Server settings, all overridable with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DATA_DIR = Path(os.environ.get("INTERPRETER_DATA_DIR", BACKEND_DIR / "data"))
MINUTES_DIR = DATA_DIR / "minutes"
# Shared web UI (also packaged into the Android app).
UI_DIR = Path(os.environ.get("INTERPRETER_UI_DIR", REPO_ROOT / "ui"))
CHROME_PROFILE_DIR = Path(os.environ.get("CHROME_PROFILE_DIR", DATA_DIR / "chrome-profile"))

# Claude models. Claude 3.5 Haiku / 3.5 Sonnet are retired; these are their current successors.
INTERPRET_MODEL = os.environ.get("INTERPRET_MODEL", "claude-haiku-5-5")
INTERPRET_EFFORT = os.environ.get("INTERPRET_EFFORT", "low")
MINUTES_MODEL = os.environ.get("MINUTES_MODEL", "claude-sonnet-5-5")
MINUTES_EFFORT = os.environ.get("MINUTES_EFFORT", "high")

# Speech recognition (faster-whisper).
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
# Tiny model just to choose between the meeting's two languages: a full encoder pass of the
# main model costs as much as the transcription itself on a laptop CPU.
WHISPER_LID_MODEL = os.environ.get("WHISPER_LID_MODEL", "tiny")
# Settings choice "accurate" / "fast" -> main recognition model.
STT_MODELS = {"accurate": "small", "fast": "base"}
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")

# End of utterance: this much silence after speech triggers interpretation.
SILENCE_SECONDS = float(os.environ.get("SILENCE_SECONDS", "1.4"))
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
# While the avatar is silent only breathing moves: fewer frames leave the CPU to recognition.
VIDEO_IDLE_FPS = int(os.environ.get("VIDEO_IDLE_FPS", "5"))
VIDEO_JPEG_QUALITY = int(os.environ.get("VIDEO_JPEG_QUALITY", "80"))

# Optional shared secret for the app-facing API (Authorization: Bearer <token>).
API_TOKEN = os.environ.get("INTERPRETER_API_TOKEN") or None

# Claude API credential and endpoint. INTERPRETER_ANTHROPIC_API_KEY is a fallback for hosts that
# reserve or strip ANTHROPIC_API_KEY (e.g. Claude Code cloud sessions). The endpoint is pinned so a
# host-level ANTHROPIC_BASE_URL meant for another tool is not picked up.
ANTHROPIC_BASE_URL = os.environ.get("INTERPRETER_ANTHROPIC_BASE_URL", "https://api.anthropic.com")


def make_anthropic_client():
    import anthropic

    return anthropic.AsyncAnthropic(
        api_key=os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("INTERPRETER_ANTHROPIC_API_KEY"),
        base_url=ANTHROPIC_BASE_URL,
    )
