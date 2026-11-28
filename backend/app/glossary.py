"""Domain glossaries (IT·AI, trade, concerts/live shows) loaded from glossary.json.

The glossary is rendered into the interpreter's system prompt in a fixed order
so the prompt is byte-identical across requests and stays in the prompt cache.
Edit glossary.json to add terms; restart the server to pick them up.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

GLOSSARY_PATH = Path(__file__).with_name("glossary.json")

Domain = Literal["it_ai", "trade", "concert"]
DOMAIN_ORDER: tuple[str, ...] = ("it_ai", "trade", "concert")


@lru_cache(maxsize=1)
def load_glossary() -> dict:
    data = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    domains = data["domains"]
    missing = set(DOMAIN_ORDER) - set(domains)
    if missing:
        raise ValueError(f"glossary.json is missing domains: {sorted(missing)}")
    return domains


def domain_name(domain: str, language: str = "en") -> str:
    return load_glossary()[domain]["name"][language]


def render_glossary() -> str:
    """All domains as Markdown tables, in a stable order."""
    parts: list[str] = []
    domains = load_glossary()
    for key in DOMAIN_ORDER:
        parts.append(f"### {domains[key]['name']['en']} [{key}]")
        parts.append("| Korean | Indonesian | English | Note |")
        parts.append("|---|---|---|---|")
        for term in domains[key]["terms"]:
            parts.append(f"| {term['ko']} | {term['id']} | {term['en']} | {term.get('note', '')} |")
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def recognition_hints(language: str, limit_chars: int = 400) -> str:
    """Glossary terms in one language, used to bias speech recognition."""
    words: list[str] = []
    for key in DOMAIN_ORDER:
        for term in load_glossary()[key]["terms"]:
            words.append(term[language].split(" / ")[0].split(" (")[0])
    hint = ", ".join(dict.fromkeys(words))
    return hint[:limit_chars].rsplit(",", 1)[0]
