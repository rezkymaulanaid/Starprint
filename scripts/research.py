"""Script research and generation via Groq (OpenAI-compatible API).

The model must return a single JSON object matching the schema documented in
README.md. We validate hard: three distinct variants, real sources, the required
disclaimer, no duplicate title/thesis, and no promises or personal predictions.

Offline mode (`--offline`, or no GROQ_API_KEY) loads content/sample_episode.json.
That fixture exists so CI and `--dry-run` can exercise the full media pipeline
without spending a token. It is clearly labelled in logs and never uploaded:
production publishing requires a real Groq response.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from utils import (
    ROOT,
    ResearchError,
    episode_word_count,
    load_json,
    slugify,
    word_count,
)

log = logging.getLogger("starprint.research")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# llama-3.3-70b-versatile was shut down by Groq on 2026-08-16. Override with
# config.yaml `research.model` or the GROQ_MODEL environment variable.
DEFAULT_MODEL = "openai/gpt-oss-120b"
DISCLAIMER = (
    "For entertainment and educational purposes only. "
    "Not psychological, medical, or financial advice."
)

SYSTEM_PROMPT = """You are the head writer for Starprint, a YouTube channel about personality psychology.
Positioning: MBTI and cognitive functions, life path/numerology as tradition, zodiac as folklore and history.
You are NOT a fortune teller, therapist, doctor, lawyer, or financial adviser.

HARD RULES
1. Every episode has its own thesis and its own structure. Never reuse a template and swap nouns.
2. Every factual claim must be traceable to at least two real, checkable sources (books, peer-reviewed
   studies, reputable reference works). Put them in the `sources` array. Do not invent sources, authors,
   years, DOIs, or quotations. If unsure, choose a broader, well-known source instead.
3. Frame personality systems as traditions, folklore, or popular psychology. No personal predictions.
   Never promise wealth, love, success, health, or any outcome. No "as an INFJ you will...".
4. The description must contain this exact sentence:
   "For entertainment and educational purposes only. Not psychological, medical, or financial advice."
5. Narration uses a general "we/you", never an AI persona giving sensitive advice.
6. Be accurate about what evidence says. If a typology lacks scientific support, say so plainly.
7. Tone: curious, warm, slightly contrarian. Not sensational. No fake clickbait.

WRITING STANDARD
- Long-form narration: 1200-1700 words total, 5-7 chapters.
- Hook (first 15 seconds) contains the thesis or a sharp question. Never start with a greeting.
- Each chapter: claim -> evidence -> practical implication.
- Short sentences. Spoken English. Explain jargon the first time it appears.
- Include one "myth vs reality" or contrarian moment per episode.
- 2-3 short_clips (25-45 seconds of narration each), one idea per clip. First two seconds hook.
  Soft CTA in the clip: mention the full breakdown is on the channel.
- Titles under 70 characters, honest, specific. No ALL CAPS, no fake urgency.
- English for a global US/UK/CA/AU audience.

Return ONLY valid JSON. No markdown fences, no commentary."""

VARIANT_TEMPLATE = """Create variant {number} of 3 for today's Starprint episode.

DATE: {date}
EPISODE_ID: {episode_id}
SERIES: {series}
PLANNED TOPIC: {topic}
PLANNED THESIS ANGLE: {thesis_angle}
{thesis_line}

ALREADY PUBLISHED (do not repeat these titles or theses):
{history}
{siblings}
THIS VARIANT'S ROLE: {role}
{feedback}
Return this exact JSON shape (one variant only):
{{
  "thesis": "one sentence, the central claim of the whole episode",
  "variant": {{
    "variant": {number},
    "angle": "short description of the angle",
    "title": "<=70 chars",
    "hook": "1-2 sentences that open the episode",
    "chapters": [
      {{
        "heading": "chapter title",
        "narration": "spoken narration, 150-280 words",
        "visual_brief": "what the viewer should see",
        "pixabay_video_keywords": ["2-5 concrete english search phrases"],
        "pixabay_photo_keywords": ["2-5 concrete english search phrases"],
        "card_text": "short on-screen text, <=80 chars"
      }}
    ],
    "outro": "2-4 sentences, soft subscribe/comment prompt, no promises",
    "sources": [
      {{"title": "real work or study", "author": "author", "year": 1949, "note": "what it supports"}}
    ],
    "short_clips": [
      {{"hook": "first line", "narration": "25-45 seconds, 70-110 words", "caption_style": "bold_center"}}
    ],
    "description": "2-4 short paragraphs plus sources summary and the required disclaimer sentence",
    "tags": ["8-15 specific tags"],
    "thumbnail": {{"headline": "3-6 words", "subline": "3-8 words", "concept": "one sentence visual concept"}}
  }}
}}

At least 2 real sources. 5-7 chapters. 2 or 3 short_clips.
Total narration (hook + all chapters + outro) must be {lo}-{hi} words."""

VARIANT_ROLES = {
    1: "the most accessible telling.",
    2: "the most contrarian telling, but fair.",
    3: "the most historical and cultural telling.",
}


def _episode_id(day: str, plan_item: dict[str, Any]) -> str:
    return f"{day}-{slugify(str(plan_item.get('id') or plan_item.get('topic') or 'episode'))}"


def choose_plan_item(
    plan: dict[str, Any],
    history: list[dict[str, Any]],
    skip_ids: set[str] | None = None,
) -> dict[str, Any]:
    published = {str(item.get("topic", "")).strip().lower() for item in history}
    skip_ids = skip_ids or set()
    for item in plan.get("episodes", []):
        status = str(item.get("status", "queued")).lower()
        topic = str(item.get("topic", "")).strip().lower()
        item_id = str(item.get("id", ""))
        already_drafted = any(
            re.fullmatch(r"(?:\d{4}-\d{2}-\d{2}-)?" + re.escape(item_id), pid) for pid in skip_ids
        )
        if status == "queued" and topic and topic not in published and not already_drafted:
            return item
    raise ResearchError(
        "No queued episode left in content/plan.yaml (or all queued topics are already drafted). "
        "Add a new topic before the next draft."
    )


def _length_bounds(cfg: dict[str, Any]) -> tuple[int, int, int, int]:
    """(target_lo, target_hi, hard_min, hard_max) words for one long-form variant."""
    lo, hi = cfg["video"]["long_form"].get("target_words", [1200, 1700])
    return lo, hi, max(1000, int(lo * 0.97)), int(hi * 1.15)


def _length_problems(variant: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    lo, hi, hard_min, hard_max = _length_bounds(cfg)
    count = episode_word_count(variant)
    if hard_min <= count <= hard_max:
        return []
    return [
        f"variant {variant.get('variant')}: total narration is {count} words; "
        f"target is {lo}-{hi} (hard limit {hard_min}-{hard_max}). "
        "Too short to fill an 8-minute video."
    ]


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "of", "and", "to", "in", "is", "it", "you", "your", "why", "how"}
    return {w for w in _normalise(text).split() if w not in stop and len(w) > 2}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


FORBIDDEN_PATTERNS = [
    r"\bguarantee[ds]?\b",
    r"\bwill (make|bring) you (rich|wealthy|successful)\b",
    r"\byou will (marry|find love|get rich|succeed)\b",
    r"\bpredicts? your (future|death|wealth)\b",
    r"\bcures? (your )?(anxiety|depression|illness)\b",
    r"\bmedical advice\b",
    r"\binvest(ing)? in\b.*\b(stock|crypto|bitcoin)\b",
]


def _check_compliance(variant: dict[str, Any], idx: int) -> list[str]:
    problems: list[str] = []
    title = str(variant.get("title", ""))
    if not title or len(title) > 70:
        problems.append(f"variant {idx}: title must be 1-70 characters")
    if not variant.get("angle") or not variant.get("hook"):
        problems.append(f"variant {idx}: angle and hook are required")
    chapters = variant.get("chapters") or []
    if not (5 <= len(chapters) <= 7):
        problems.append(f"variant {idx}: expected 5-7 chapters, got {len(chapters)}")
    for i, chapter in enumerate(chapters, 1):
        if word_count(str(chapter.get("narration", ""))) < 80:
            problems.append(f"variant {idx} chapter {i}: narration too short")
        for key in ("heading", "visual_brief", "card_text"):
            if not chapter.get(key):
                problems.append(f"variant {idx} chapter {i}: missing {key}")
        for key in ("pixabay_video_keywords", "pixabay_photo_keywords"):
            if not chapter.get(key):
                problems.append(f"variant {idx} chapter {i}: missing {key}")

    sources = variant.get("sources") or []
    if len(sources) < 2:
        problems.append(f"variant {idx}: at least 2 sources are required")
    for i, source in enumerate(sources, 1):
        if not source.get("title") or not source.get("author") or not source.get("year"):
            problems.append(f"variant {idx} source {i}: title, author and year are required")
        try:
            year = int(source.get("year", 0))
            if not 1800 <= year <= 2100:
                raise ValueError
        except (TypeError, ValueError):
            problems.append(f"variant {idx} source {i}: year must be a plausible integer")

    clips = variant.get("short_clips") or []
    if not (2 <= len(clips) <= 3):
        problems.append(f"variant {idx}: expected 2-3 short_clips, got {len(clips)}")
    for i, clip in enumerate(clips, 1):
        words = word_count(str(clip.get("narration", "")))
        if not 60 <= words <= 130:
            problems.append(f"variant {idx} short clip {i}: narration must be 60-130 words")

    description = str(variant.get("description", ""))
    if DISCLAIMER not in description:
        problems.append(f"variant {idx}: description must contain the exact disclaimer")

    tags = variant.get("tags") or []
    if not (8 <= len(tags) <= 15):
        problems.append(f"variant {idx}: expected 8-15 tags, got {len(tags)}")
    thumb = variant.get("thumbnail") or {}
    if not thumb.get("headline") or not thumb.get("subline") or not thumb.get("concept"):
        problems.append(f"variant {idx}: thumbnail headline/subline/concept required")

    text = " ".join(
        [
            title,
            str(variant.get("hook", "")),
            str(variant.get("outro", "")),
            description,
            " ".join(str(c.get("narration", "")) for c in chapters),
            " ".join(str(c.get("narration", "")) for c in clips),
        ]
    ).lower()
    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, text):
            problems.append(f"variant {idx}: forbidden promise/advice phrasing /{pattern}/")
    return problems


def validate_episode(data: dict[str, Any], cfg: dict[str, Any], history: list[dict[str, Any]]) -> None:
    """Raise ResearchError with every problem found (no partial acceptance)."""
    problems: list[str] = []
    for key in ("episode_id", "type", "series", "thesis", "variants"):
        if not data.get(key):
            problems.append(f"missing top-level field: {key}")
    if problems:
        raise ResearchError("Invalid episode JSON:\n- " + "\n- ".join(problems))

    variants = data["variants"]
    if len(variants) != 3:
        problems.append(f"expected exactly 3 variants, got {len(variants)}")
    seen_variants: set[int] = set()
    for idx, variant in enumerate(variants, 1):
        number = variant.get("variant")
        if number not in (1, 2, 3):
            problems.append(f"variant {idx}: variant number must be 1, 2 or 3")
        elif number in seen_variants:
            problems.append(f"variant {idx}: duplicate variant number {number}")
        else:
            seen_variants.add(number)
        problems.extend(_check_compliance(variant, idx))

    if {v.get("variant") for v in variants} != {1, 2, 3}:
        problems.append("variants must be numbered 1, 2 and 3 exactly once")

    titles = [str(v.get("title", "")).strip().lower() for v in variants]
    if len(set(titles)) != len(titles):
        problems.append("the three variants must have different titles")

    lo, hi, hard_min, hard_max = _length_bounds(cfg)
    for variant in variants:
        problems.extend(_length_problems(variant, cfg))
        count = episode_word_count(variant)
        if hard_min <= count <= hard_max and not lo - 100 <= count <= hi + 150:
            log.warning(
                "Variant %s narration is %d words, slightly outside target %d-%d",
                variant.get("variant"), count, lo, hi,
            )

    for variant in variants:
        title, thesis = str(variant.get("title", "")), str(data.get("thesis", ""))
        for old in history:
            old_title = str(old.get("title", ""))
            old_thesis = str(old.get("thesis", ""))
            if _jaccard(title, old_title) >= 0.7:
                problems.append(
                    f"variant {variant.get('variant')}: title repeats a published episode ({old_title!r})"
                )
            if old_thesis and _jaccard(thesis, old_thesis) >= 0.75:
                problems.append("thesis repeats a published episode; pick a new claim")

    if problems:
        raise ResearchError("Episode failed validation:\n- " + "\n- ".join(problems))


def _strip_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ResearchError("Groq returned no JSON object")
    return text[start : end + 1]


class RateLimitError(ResearchError):
    """Groq answered 429 (or 413 for a request over the per-minute token budget)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def _retry_after(response: Any) -> float | None:
    header = response.headers.get("retry-after")
    try:
        return float(header)
    except (TypeError, ValueError):
        pass
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", response.text or "")
    if match:
        return int(match.group(1) or 0) * 60 + float(match.group(2))
    return None


def _model(cfg: dict[str, Any]) -> str:
    return os.getenv("GROQ_MODEL") or str((cfg.get("research") or {}).get("model") or DEFAULT_MODEL)


def _call_groq(
    prompt: str, api_key: str, model: str, *, max_tokens: int = 5500, reasoning_effort: str = "low"
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.85,
        "max_completion_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    if model.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def post() -> Any:
        return requests.post(
            f"{GROQ_BASE_URL}/chat/completions", headers=headers, json=payload, timeout=240
        )

    response = post()
    if response.status_code == 400 and "response_format" in (response.text or ""):
        # Some models reject JSON mode; the prompt already demands bare JSON.
        payload.pop("response_format")
        response = post()
    if response.status_code == 429:
        raise RateLimitError(
            f"Groq rate limit hit (429): {(response.text or '')[:200]}", _retry_after(response)
        )
    if response.status_code == 413:
        raise RateLimitError(
            "Groq says the request exceeds the tokens-per-minute budget (413); "
            "waiting for the window to reset"
        )
    if response.status_code >= 500:
        raise ResearchError(f"Groq upstream error {response.status_code}")
    if response.status_code != 200:
        raise ResearchError(f"Groq error {response.status_code}: {response.text[:500]}")
    body = response.json()
    choice = body.get("choices", [{}])[0]
    content = choice.get("message", {}).get("content", "")
    if choice.get("finish_reason") == "length":
        raise ResearchError("Groq output was cut off (max_completion_tokens reached)")
    if not content:
        raise ResearchError(f"Groq returned an empty completion: {json.dumps(body)[:500]}")
    return json.loads(_strip_json(content))


def _generate_variants(
    plan_item: dict[str, Any],
    history: list[dict[str, Any]],
    cfg: dict[str, Any],
    day: str,
    episode_id: str,
    api_key: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate the 3 variants one request at a time.

    The free Groq plan allows ~8K tokens per minute, which is less than three full
    scripts, so each variant is its own request, paced by `research.pause_seconds`.
    """
    rc = cfg.get("research") or {}
    model = _model(cfg)
    pause = float(rc.get("pause_seconds", 62))
    max_tokens = int(rc.get("max_output_tokens", 5500))
    effort = str(rc.get("reasoning_effort", "low"))
    lo, hi, _, _ = _length_bounds(cfg)
    history_summary = "\n".join(
        f"- {item.get('title', '')} | thesis: {item.get('thesis', '')}" for item in history[-20:]
    ) or "- none yet (this is the first episode)"

    thesis = ""
    variants: list[dict[str, Any]] = []
    next_ok = 0.0
    for number in (1, 2, 3):
        siblings = ""
        if variants:
            siblings = "\nALREADY WRITTEN VARIANTS (yours must differ in angle, hook and chapter structure):\n" + "\n".join(
                f"- v{v['variant']}: {v.get('title', '')} | {v.get('angle', '')} | {v.get('hook', '')}"
                for v in variants
            ) + "\n"
        problems: list[str] = []
        last_error: Exception | None = None
        for attempt in range(1, 4):
            feedback = ""
            if problems:
                feedback = "\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix every item:\n" + "\n".join(
                    f"- {p}" for p in problems[:8]
                ) + "\n"
            prompt = VARIANT_TEMPLATE.format(
                number=number, date=day, episode_id=episode_id,
                series=plan_item.get("series", "psychology_of_personality"),
                topic=plan_item.get("topic", ""), thesis_angle=plan_item.get("thesis_angle", ""),
                thesis_line=(f"THESIS (keep it exactly): {thesis}" if thesis else "Write the thesis yourself."),
                history=history_summary, siblings=siblings, role=VARIANT_ROLES[number],
                feedback=feedback, lo=lo, hi=hi,
            )
            delay = next_ok - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            try:
                data = _call_groq(prompt, api_key, model, max_tokens=max_tokens, reasoning_effort=effort)
                next_ok = time.monotonic() + pause
                variant = data.get("variant")
                if not isinstance(variant, dict):
                    raise ResearchError("response has no 'variant' object")
                variant["variant"] = number
                for position, clip in enumerate(variant.get("short_clips") or [], 1):
                    if isinstance(clip, dict):
                        clip["index"] = position
                problems = _check_compliance(variant, number) + _length_problems(variant, cfg)
                if problems:
                    raise ResearchError("; ".join(problems[:3]))
                if not thesis:
                    thesis = str(data.get("thesis") or "").strip()
                    if not thesis:
                        raise ResearchError("response has no 'thesis'")
                variants.append(variant)
                break
            except RateLimitError as exc:
                if exc.retry_after and exc.retry_after > 180:
                    raise ResearchError(
                        f"Groq quota exhausted (retry in {exc.retry_after:.0f}s): {exc}"
                    ) from exc
                next_ok = time.monotonic() + max(pause, (exc.retry_after or 0) + 1)
                last_error = exc
                log.warning("Variant %d attempt %d/3 rate-limited: %s", number, attempt, exc)
            except (ResearchError, json.JSONDecodeError, requests.RequestException) as exc:
                next_ok = time.monotonic() + pause
                last_error = exc
                log.warning("Variant %d attempt %d/3 failed: %s", number, attempt, exc)
        else:
            raise ResearchError(
                f"Variant {number} failed after 3 attempts: {last_error}"
            ) from last_error
        log.info("Variant %d ready (%d words)", number, episode_word_count(variants[-1]))
    return thesis, variants


def generate_episode(
    plan_item: dict[str, Any],
    history: list[dict[str, Any]],
    cfg: dict[str, Any],
    day: str,
    *,
    offline: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    episode_id = _episode_id(day, plan_item)
    api_key = api_key or os.getenv("GROQ_API_KEY")

    if offline:
        fixture = ROOT / "content" / "sample_episode.json"
        data = load_json(fixture)
        if not data:
            raise ResearchError(f"Offline fixture missing: {fixture}")
        data["episode_id"] = episode_id
        data["series"] = plan_item.get("series", data.get("series"))
        log.warning(
            "OFFLINE FIXTURE in use: %s. This content is for pipeline testing, not publishing.",
            fixture,
        )
    elif not api_key:
        raise ResearchError(
            "GROQ_API_KEY is not set. Add it to .env, or run with --offline to use the "
            "sample fixture for a local smoke test. The fixture is never uploaded "
            "unless you explicitly ask for it."
        )
    else:
        thesis, variants = _generate_variants(plan_item, history, cfg, day, episode_id, api_key)
        data = {
            "episode_id": episode_id,
            "type": "long_form",
            "series": plan_item.get("series", "psychology_of_personality"),
            "thesis": thesis,
            "variants": variants,
        }

    validate_episode(data, cfg, history)
    log.info("Episode %s ready with 3 variants (offline=%s)", episode_id, offline)
    return data


def save_episode(episode: dict[str, Any], cfg: dict[str, Any]) -> Path:
    from utils import write_json

    out_dir = ROOT / cfg["paths"].get("episodes_dir", "content/episodes")
    return write_json(out_dir / f"{episode['episode_id']}.json", episode)


def load_episode(episode_id: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    path = ROOT / cfg["paths"].get("episodes_dir", "content/episodes") / f"{episode_id}.json"
    return load_json(path)
