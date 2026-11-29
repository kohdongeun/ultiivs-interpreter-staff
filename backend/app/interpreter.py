"""Consecutive interpretation with the Claude API and prompt caching.

The system prompt (role instructions + the full glossary for every domain)
is static and marked with ``cache_control``. Everything that varies per
request - languages, domain, the utterance, the conversation so far - goes
into ``messages`` after the cached prefix, so every request reuses the same
cached system prompt regardless of domain or language pair.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import anthropic

from .glossary import DOMAIN_NAMES, render_glossary
from .voices import LANGUAGE_NAMES

MODEL = os.environ.get("INTERPRETER_MODEL", "claude-opus-5-5")
# Interpretation is latency-sensitive and short; low effort keeps turns fast.
EFFORT = os.environ.get("INTERPRETER_EFFORT", "low")
MAX_TOKENS = 16000
# Number of previous turns sent as context for consistent terminology.
HISTORY_TURNS = 6

SYSTEM_PROMPT = f"""You are a professional consecutive interpreter working between Korean, Indonesian and English for business meetings, technical sessions, trade negotiations and live concert operations.

How to interpret:
- Render the speaker's full meaning faithfully in the target language. Do not summarize, add, omit or comment.
- Keep the speaker's register and tone. Business speech stays polite and formal (Korean: 합쇼체/해요체 as appropriate; Indonesian: bahasa baku, Bapak/Ibu forms of address).
- Use the glossary below for domain terms. When a glossary term appears, use its listed equivalent in the target language. For terms not in the glossary, use the standard industry term.
- Keep proper nouns, brand names, product names, model names and numbers exactly as given; convert units or currencies only if the speaker does.
- Output only the interpretation text that will be read aloud. No quotation marks, notes, romanization or explanations.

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


@dataclass
class Session:
    domain: str
    history: list[Turn] = field(default_factory=list)


class Interpreter:
    def __init__(self, client: anthropic.AsyncAnthropic | None = None) -> None:
        if client is None:
            # INTERPRETER_ANTHROPIC_API_KEY is a fallback for hosts that reserve or strip
            # ANTHROPIC_API_KEY (e.g. Claude Code cloud sessions). The base URL is pinned so
            # a host-level ANTHROPIC_BASE_URL meant for another tool is not picked up.
            client = anthropic.AsyncAnthropic(
                api_key=os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("INTERPRETER_ANTHROPIC_API_KEY"),
                base_url=os.environ.get(
                    "INTERPRETER_ANTHROPIC_BASE_URL", "https://api.anthropic.com"
                ),
            )
        self.client = client

    @staticmethod
    def build_user_message(
        text: str, source_lang: str, target_lang: str, domain: str, history: list[Turn]
    ) -> str:
        lines = [
            f"Domain: {DOMAIN_NAMES[domain]} [{domain}]",
            f"Interpret from {LANGUAGE_NAMES[source_lang]} to {LANGUAGE_NAMES[target_lang]}.",
        ]
        recent = history[-HISTORY_TURNS:]
        if recent:
            lines.append("")
            lines.append("Earlier in this session (for context and consistent terminology):")
            for turn in recent:
                lines.append(
                    f"- [{turn.source_lang}->{turn.target_lang}] {turn.source_text} => {turn.translation}"
                )
        lines.append("")
        lines.append("Utterance to interpret:")
        lines.append(text)
        return "\n".join(lines)

    async def interpret(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        domain: str,
        history: list[Turn] | None = None,
    ) -> InterpretResult:
        user_message = self.build_user_message(
            text, source_lang, target_lang, domain, history or []
        )
        try:
            response = await self._create(user_message)
        except TypeError as exc:
            # The SDK raises TypeError before sending when it finds no credential.
            if "authentication" in str(exc):
                raise MissingCredentials(str(exc)) from exc
            raise
        if response.stop_reason == "refusal":
            raise InterpretationRefused(
                getattr(response.stop_details, "explanation", None) or "Request was declined."
            )
        translation = "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
        usage = response.usage
        return InterpretResult(
            translation=translation,
            model=response.model,
            input_tokens=usage.input_tokens,
            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            cache_read_input_tokens=usage.cache_read_input_tokens or 0,
            output_tokens=usage.output_tokens,
        )

    async def _create(self, user_message: str):
        return await self.client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            output_config={"effort": EFFORT},
            # If the model declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": user_message}],
        )
