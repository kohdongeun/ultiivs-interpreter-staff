"""Settings saved on this PC by the desktop program (Claude API key, optional app token).

They live in DATA_DIR/settings.json and are applied to the process environment at start-up and
whenever the UI changes them, so the rest of the server keeps reading plain environment variables.
"""

from __future__ import annotations

import json
import os
import socket

from . import config

SETTINGS_PATH = config.DATA_DIR / "settings.json"
# settings.json key -> environment variable it feeds
ENV_KEYS = {
    "anthropic_api_key": "INTERPRETER_ANTHROPIC_API_KEY",
    "api_token": "INTERPRETER_API_TOKEN",
    "stt_speed": "INTERPRETER_STT_SPEED",  # "accurate" (small) or "fast" (base)
}


def load() -> dict:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def apply(values: dict) -> None:
    for key, env in ENV_KEYS.items():
        if key not in values:
            continue
        if values[key]:
            os.environ[env] = values[key]
        else:
            os.environ.pop(env, None)
    config.API_TOKEN = os.environ.get("INTERPRETER_API_TOKEN") or None


def save(changes: dict) -> dict:
    values = {**load(), **{k: (v or "").strip() for k, v in changes.items() if k in ENV_KEYS}}
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(values, indent=2), encoding="utf-8")
    apply(values)
    return values


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("INTERPRETER_ANTHROPIC_API_KEY"))


def lan_addresses() -> list[str]:
    """IPv4 addresses a phone on the same network can use to reach this PC."""
    found: list[str] = []
    try:  # the address of the interface that routes outwards (no packet is sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    return [a for a in dict.fromkeys(found) if not a.startswith("127.")]
