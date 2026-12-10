"""Bilingual meeting minutes with Claude (structured output), saved as JSON and Markdown."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from . import config
from .voices import LANGUAGE_NAMES

MAX_TOKENS = 16000


class Bilingual(BaseModel):
    """The same content written in the meeting's first and second language."""

    first: str = Field(description="Text in the first meeting language")
    second: str = Field(description="The same text in the second meeting language")


class ActionItem(BaseModel):
    task: Bilingual
    owner: str = Field(description="Name of the person responsible, only if a speaker named them for this task in the meeting; otherwise an empty string")
    due: str = Field(description="Deadline as stated in the meeting; empty if not stated")


class Minutes(BaseModel):
    title: Bilingual
    summary: Bilingual = Field(description="3-6 sentence summary of the meeting")
    key_points: list[Bilingual] = Field(description="Main discussion points")
    agreed_terms: list[Bilingual] = Field(
        description="Concrete agreements and conditions (prices, quantities, dates, scope, terms)"
    )
    action_items: list[ActionItem]
    open_issues: list[Bilingual] = Field(description="Unresolved questions or items needing follow-up")


SYSTEM = """You write accurate, concise meeting minutes from interpreted meeting transcripts.

Rules:
- Use only what was said in the transcript (and the briefing for names and context). Never invent agreements, owners, numbers or dates. If something was not agreed, put it under open issues, not agreed terms.
- Action item owner: write a person's name only when a speaker explicitly named that person as responsible for the task. If the transcript only says "we", "our side" or a company, or names nobody, leave owner empty; do not fill it from the briefing's attendee list or guess. Apply the same rule to due dates. A missing owner or due date never removes an item: still list every commitment or follow-up task that was stated (e.g. "we will complete shipment by the 15th"), with only the unknown field empty.
- Keep all numbers, prices, quantities, dates, company, product and person names exactly as stated.
- Every field has two versions, "first" and "second": write each in the language named for it. Both versions must say the same thing; do not summarise one more than the other.
- Write in a professional business register (Korean: 합쇼체 or noun-ending minutes style; Indonesian: bahasa baku)."""


def format_transcript(entries: list[dict]) -> str:
    lines = []
    for e in entries:
        stamp = e.get("time", "")
        lines.append(
            f"[{stamp}] ({e['source_lang']}) {e['source_text']}\n"
            f"          -> ({e['target_lang']}) {e['translation']}"
        )
    return "\n".join(lines)


class MinutesWriter:
    def __init__(self, client: anthropic.AsyncAnthropic | None = None, model: str | None = None) -> None:
        self.client = client or config.make_anthropic_client()
        self.model = model or config.MINUTES_MODEL

    async def write(
        self, languages: tuple[str, str], transcript: list[dict], briefing: str | None
    ) -> Minutes:
        first, second = (LANGUAGE_NAMES[lang] for lang in languages)
        user = (
            f'Meeting languages: "first" = {first}, "second" = {second}.\n\n'
            + (f"Briefing:\n{briefing.strip()}\n\n" if briefing and briefing.strip() else "")
            + "Transcript (each utterance with its interpretation):\n"
            + (format_transcript(transcript) or "(no utterances were interpreted)")
            + "\n\nWrite the minutes."
        )
        response = await self.client.beta.messages.parse(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            output_config={"effort": config.MINUTES_EFFORT},
            # If the model declines, the API retries on a fallback model within the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_format=Minutes,
            messages=[{"role": "user", "content": user}],
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"Minutes generation stopped: {response.stop_reason}")
        return response.parsed_output


def render_markdown(minutes: Minutes, languages: tuple[str, str], meta: dict) -> str:
    a, b = (LANGUAGE_NAMES[lang] for lang in languages)

    def both(text: Bilingual) -> str:
        return f"{text.first}\n\n> {text.second}"

    def items(rows: list[Bilingual]) -> str:
        return "\n".join(f"- {r.first}\n  - _{r.second}_" for r in rows) or "- —"

    actions = "\n".join(
        f"| {i.task.first}<br>_{i.task.second}_ | {i.owner or '—'} | {i.due or '—'} |"
        for i in minutes.action_items
    ) or "| — | — | — |"
    return f"""# {minutes.title.first}
_{minutes.title.second}_

- Meeting: {meta.get('meeting_url', '')}
- Started: {meta.get('started_at', '')} · Ended: {meta.get('ended_at', '')}
- Languages: {a} / {b} · Interpreter: {meta.get('character', '')}

## Summary
{both(minutes.summary)}

## Key points
{items(minutes.key_points)}

## Agreed terms
{items(minutes.agreed_terms)}

## Action items
| Task | Owner | Due |
|---|---|---|
{actions}

## Open issues
{items(minutes.open_issues)}
"""


def save_minutes(
    meeting_id: str, minutes: Minutes, languages: tuple[str, str], meta: dict, transcript: list[dict],
    directory: Path | None = None,
) -> dict:
    directory = directory or config.MINUTES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "meeting_id": meeting_id,
        "languages": list(languages),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **meta,
        "minutes": minutes.model_dump(),
        "transcript": transcript,
    }
    json_path = directory / f"{meeting_id}.json"
    md_path = directory / f"{meeting_id}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(minutes, languages, meta), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path), "data": payload}
