"""Consecutive interpretation with the Claude API and prompt caching.

System prompt layout (two cache breakpoints):
  1. Static instructions + the full glossary. Identical for every request and
     every meeting, so it is shared across all meetings in the cache.
  2. The meeting briefing. Fixed for the length of one meeting, so it caches
     per meeting.
Everything that varies per utterance (direction, recent context, the
utterance itself) goes in the user message, after both breakpoints.
"""

from __future__ import annotations

import re
import logging

from dataclasses import dataclass

import anthropic

from . import config
from .glossary import render_glossary
from .voices import LANGUAGE_NAMES

MAX_TOKENS = 16000
HISTORY_TURNS = 6

log = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You are a professional consecutive interpreter working between Korean, Indonesian and English in live online meetings: business meetings, IT and AI technical sessions, trade negotiations and concert or live-show operations.

How to interpret:
- Render the speaker's full meaning faithfully in the target language. Do not summarize, add, omit or comment.
- The source text comes from speech recognition and may contain recognition errors or filler words. Silently correct obvious recognition errors using context and the glossary; drop fillers (um, 어, eh).
- Keep the speaker's register. Business speech stays polite and formal (Korean: 합쇼체/해요체 as appropriate; Indonesian: bahasa baku with Bapak/Ibu forms of address).
- Use the glossary below for domain terms: when a glossary term appears, use its listed equivalent in the target language. For other terms, use the standard industry term.
- Do not add anything the speaker did not say, including a time of day in greetings (안녕하십니까 is a time-neutral greeting: use e.g. "Halo" or "Salam sejahtera", not "Selamat siang").
- Keep proper nouns, company, brand, product and model names and all numbers, dates, prices and quantities exactly; do not convert units or currencies unless the speaker does.
- Output only the interpretation that will be spoken aloud, entirely in the target language: no quotation marks, notes, romanization or explanations. If the input contains no meaningful speech, output nothing.
- Your output is played to the meeting through a speaker the moment you write it. Never analyze, discuss or ask about the input, even when it is a fragment, garbled or ambiguous: when unsure what was meant, translate the words literally; output nothing only if no words are recognizable. A short fragment gets a short interpretation, e.g. <utterance>그 부분은 좀 더</utterance> -> "Bagian itu sedikit lagi".

## Glossary

{render_glossary()}"""


@dataclass
class Turn:
    source_lang: str
    target_lang: str
    source_text: str
    translation: str


@dataclass
class InterpretResult:
    translation: str
    model: str
    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int


class InterpretationRefused(Exception):
    """Raised when the model declines to interpret the utterance."""


class MissingCredentials(Exception):
    """Raised when no Claude API credential is configured (e.g. ANTHROPIC_API_KEY unset)."""


def system_blocks(briefing: str | None) -> list[dict]:
    blocks = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    if briefing and briefing.strip():
        blocks.append(
            {
                "type": "text",
                "text": "## Meeting briefing\n\nBackground for this meeting (participants, "
                "companies, products, agenda, preferred terms). Use it to interpret "
                "names and terms correctly.\n\n" + briefing.strip(),
                "cache_control": {"type": "ephemeral"},
            }
        )
    return blocks


def build_user_message(
    text: str, source_lang: str, target_lang: str, history: list[Turn], domain_hint: str | None = None
) -> str:
    lines = [f"Interpret from {LANGUAGE_NAMES[source_lang]} to {LANGUAGE_NAMES[target_lang]}."]
    if domain_hint:
        lines.append(f"Domain: {domain_hint}")
    recent = history[-HISTORY_TURNS:]
    if recent:
        lines.append("")
        lines.append("Earlier in this meeting (for context and consistent terminology):")
        for turn in recent:
            lines.append(f"- [{turn.source_lang}->{turn.target_lang}] {turn.source_text} => {turn.translation}")
    lines += ["", "Utterance to interpret:", f"<utterance>{text}</utterance>"]
    return "\n".join(lines)


_HANGUL = re.compile(r"[\uac00-\ud7a3]")


_META = re.compile(r"\b(literal|literally|fragment|recognition|interpretation|translation|rendering|wait)\b", re.I)


def strip_commentary(source: str, output: str) -> str:
    """Keep the interpretation when the model appends a note after a blank line."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", output) if p.strip()]
    if len(parts) > 1 and any(source in p or _META.search(p) for p in parts[1:]):
        return parts[0]
    return output


def looks_like_interpretation(source: str, output: str, target_lang: str) -> bool:
    """Guard against commentary being spoken aloud (e.g. an analysis of a garbled fragment)."""
    if not output:
        return True
    if len(output) > 3 * len(source) + 80:  # far longer than what was said
        return False
    if target_lang != "ko" and len(_HANGUL.findall(output)) > 0.2 * len(output):
        return False  # mostly Korean although the target is Indonesian/English
    return True


class Interpreter:
    def __init__(self, client: anthropic.AsyncAnthropic | None = None, model: str | None = None) -> None:
        self.client = client or config.make_anthropic_client()
        self.model = model or config.INTERPRET_MODEL

    async def interpret(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        history: list[Turn] | None = None,
        briefing: str | None = None,
        domain_hint: str | None = None,
    ) -> InterpretResult:
        user_message = build_user_message(text, source_lang, target_lang, history or [], domain_hint)
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system_blocks(briefing),
                # Low effort keeps each turn fast; interpretation is latency-sensitive.
                output_config={"effort": config.INTERPRET_EFFORT},
                messages=[{"role": "user", "content": user_message}],
            )
        except TypeError as exc:
            # The SDK raises TypeError before sending when it finds no credential.
            if "authentication" in str(exc):
                raise MissingCredentials(str(exc)) from exc
            raise
        if response.stop_reason == "refusal":
            raise InterpretationRefused(
                getattr(response.stop_details, "explanation", None) or "Request was declined."
            )
        translation = "".join(b.text for b in response.content if b.type == "text").strip()
        translation = strip_commentary(text, translation)
        if not looks_like_interpretation(text, translation, target_lang):
            log.warning("Dropped non-interpretation output for %r: %r", text, translation[:200])
            translation = ""
        usage = response.usage
        return InterpretResult(
            translation=translation,
            model=response.model,
            input_tokens=usage.input_tokens,
            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            cache_read_input_tokens=usage.cache_read_input_tokens or 0,
            output_tokens=usage.output_tokens,
        )
