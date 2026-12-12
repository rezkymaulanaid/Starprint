"""Provider-agnostic client for OpenAI-compatible chat completion APIs.

Starprint needs exactly one thing from a language model: send a system prompt
and a user prompt, get one JSON object back. Any service that implements
`POST {base_url}/chat/completions` with `Authorization: Bearer <key>` works:
Groq, OpenRouter, OpenAI, a local server such as LM Studio, or any gateway that
documents an OpenAI-compatible endpoint.

Providers differ in small ways (token-limit parameter name, JSON mode, accepted
sampling parameters). When a provider answers 400 and names the offending
parameter, the request is adapted once and retried instead of failing the run.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import requests

from utils import ResearchError

log = logging.getLogger("starprint.llm")

REQUEST_TIMEOUT = 240
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
TOKEN_FIELDS = ("max_tokens", "max_completion_tokens")

# Defaults per provider name. `custom` has no URL or model: you must supply them.
PRESETS: dict[str, dict[str, Any]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        # llama-3.3-70b-versatile was shut down by Groq on 2026-08-16.
        "model": "openai/gpt-oss-120b",
        # Groq documents 8K tokens/minute for this model: less than three full scripts.
        "pause_seconds": 62.0,
        "max_tokens_field": "max_completion_tokens",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": None,
        "pause_seconds": 0.0,
        "max_tokens_field": "max_tokens",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model": None,
        "pause_seconds": 0.0,
        "max_tokens_field": "max_completion_tokens",
    },
    "custom": {
        "base_url": None,
        "key_env": "LLM_API_KEY",
        "model": None,
        "pause_seconds": 0.0,
        "max_tokens_field": "max_tokens",
    },
}


class RateLimitError(ResearchError):
    """The provider answered 429 (or 413: request over the per-minute token budget)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class FatalLLMError(ResearchError):
    """A failure that retrying cannot fix: bad key, no credits, wrong URL or model."""


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    base_url: str
    model: str
    pause_seconds: float
    max_tokens: int
    max_tokens_field: str
    api_key: str = field(repr=False)  # never shown in logs or tracebacks
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)


def _clean_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):  # a common copy-paste mistake
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    parsed = urlparse(cleaned)
    secure = parsed.scheme == "https" and bool(parsed.netloc)
    local = parsed.scheme == "http" and parsed.hostname in LOCAL_HOSTS
    if not (secure or local):
        raise ResearchError(
            f"Invalid LLM base URL {cleaned!r}: use https:// (http:// is only allowed for "
            "localhost). Example: https://openrouter.ai/api/v1"
        )
    if parsed.username or parsed.password:
        raise ResearchError("The LLM base URL must not contain credentials; use LLM_API_KEY.")
    return cleaned


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ResearchError(f"config.yaml research.{name} must be a mapping, got {type(value).__name__}")
    return dict(value)


def resolve_settings(cfg: dict[str, Any], api_key: str | None = None) -> LLMSettings:
    """Combine environment, config.yaml and provider presets (in that priority)."""
    rc = cfg.get("research") or {}
    provider = (os.getenv("LLM_PROVIDER") or rc.get("provider") or "groq").strip().lower()
    if provider not in PRESETS:
        raise ResearchError(
            f"Unknown research.provider {provider!r}; choose one of: {', '.join(PRESETS)}"
        )
    preset = PRESETS[provider]

    raw_url = os.getenv("LLM_BASE_URL") or rc.get("base_url") or preset["base_url"]
    if not raw_url:
        raise ResearchError(
            f"Provider {provider!r} needs a base URL: set LLM_BASE_URL or research.base_url "
            "(copy it from the provider's documentation, e.g. https://host/v1)."
        )

    key = api_key or os.getenv("LLM_API_KEY") or os.getenv(preset["key_env"])
    if not key:
        names = "LLM_API_KEY" if preset["key_env"] == "LLM_API_KEY" else f"LLM_API_KEY or {preset['key_env']}"
        raise ResearchError(
            f"No API key found for provider {provider!r}. Set {names} in .env (or as a GitHub "
            "Actions secret), or run with --offline to use the sample fixture for a local smoke "
            "test. The fixture is never uploaded unless you explicitly ask for it."
        )

    model = (
        os.getenv("LLM_MODEL")
        or (os.getenv("GROQ_MODEL") if provider == "groq" else None)
        or rc.get("model")
        or preset["model"]
    )
    if not model:
        raise ResearchError(
            f"No model configured for provider {provider!r}. Set research.model in config.yaml "
            "or LLM_MODEL (use the model id exactly as the provider lists it)."
        )

    token_field = str(rc.get("max_tokens_field") or preset["max_tokens_field"])
    if token_field not in TOKEN_FIELDS:
        raise ResearchError(f"research.max_tokens_field must be one of {TOKEN_FIELDS}, got {token_field!r}")

    extra_body = _mapping(rc.get("extra_body"), "extra_body")
    if provider == "groq" and str(model).startswith("openai/gpt-oss"):
        extra_body.setdefault("reasoning_effort", str(rc.get("reasoning_effort", "low")))
    extra_headers = {str(k): str(v) for k, v in _mapping(rc.get("extra_headers"), "extra_headers").items()}

    return LLMSettings(
        provider=provider,
        base_url=_clean_base_url(str(raw_url)),
        model=str(model),
        pause_seconds=float(rc["pause_seconds"]) if "pause_seconds" in rc else float(preset["pause_seconds"]),
        max_tokens=int(rc.get("max_output_tokens", 5500)),
        max_tokens_field=token_field,
        api_key=str(key),
        extra_body=extra_body,
        extra_headers=extra_headers,
    )


def _excerpt(text: str, settings: LLMSettings, limit: int = 300) -> str:
    return (text or "").replace(settings.api_key, "***")[:limit]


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


def strip_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ResearchError("The model returned no JSON object")
    return text[start : end + 1]


def _post(settings: LLMSettings, payload: dict[str, Any]) -> Any:
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
        **settings.extra_headers,
    }
    try:
        return requests.post(
            f"{settings.base_url}/chat/completions",
            headers=headers, json=payload, timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise ResearchError(
            f"Could not reach {settings.base_url}: {_excerpt(str(exc), settings)}"
        ) from exc


def _fatal_message(settings: LLMSettings, response: Any) -> str:
    status = response.status_code
    where = f"{settings.provider} at {settings.base_url}"
    if status in (401, 403):
        return f"Authentication failed (HTTP {status}) for {where}. Check the API key."
    if status == 402:
        return f"Payment required (HTTP 402) by {where}: out of credits or no billing set up."
    if status == 404:
        return (
            f"Not found (HTTP 404) at {where}. Check the base URL and that model "
            f"{settings.model!r} exists for your account."
        )
    return f"{where} rejected the request (HTTP {status}): {_excerpt(response.text, settings)}"


def chat_json(prompt: str, system: str, settings: LLMSettings) -> dict[str, Any]:
    """One chat completion that must contain a JSON object; returns it parsed."""
    token_field = settings.max_tokens_field
    payload: dict[str, Any] = {
        "model": settings.model,
        "temperature": 0.85,
        "response_format": {"type": "json_object"},
        token_field: settings.max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        **settings.extra_body,
    }
    swapped = False
    response = _post(settings, payload)
    for _ in range(3):
        if response.status_code != 400:
            break
        text = (response.text or "").lower()
        adapted = False
        for name in ("response_format", "temperature"):
            if name in text and name in payload and name not in settings.extra_body:
                payload.pop(name)
                log.info("%s rejected %r; retrying without it", settings.provider, name)
                adapted = True
                break
        if not adapted and not swapped and token_field in text:
            other = TOKEN_FIELDS[1 - TOKEN_FIELDS.index(token_field)]
            payload[other] = payload.pop(token_field)
            log.info("%s rejected %r; retrying with %r", settings.provider, token_field, other)
            token_field, swapped, adapted = other, True, True
        if not adapted:
            break
        response = _post(settings, payload)

    status = response.status_code
    if status in (429, 413):
        raise RateLimitError(
            f"{settings.provider} rate limit or token budget hit (HTTP {status}): "
            f"{_excerpt(response.text, settings, 200)}",
            _retry_after(response),
        )
    if status == 408 or status >= 500:
        raise ResearchError(f"{settings.provider} upstream error (HTTP {status})")
    if status >= 400:
        raise FatalLLMError(_fatal_message(settings, response))

    try:
        body = response.json()
    except ValueError as exc:
        kind = response.headers.get("content-type", "unknown")
        raise FatalLLMError(
            f"{settings.base_url} did not return JSON (content-type {kind}). The base URL probably "
            "points at a web page instead of the API."
        ) from exc
    if not isinstance(body, dict):
        raise ResearchError("The provider returned JSON that is not an object")
    if body.get("error") and not body.get("choices"):
        raise ResearchError(
            f"{settings.provider} returned an error: {_excerpt(json.dumps(body['error']), settings)}"
        )
    choices = body.get("choices") or []
    if not choices:
        raise ResearchError(f"{settings.provider} returned no choices")
    choice = choices[0]
    if choice.get("error"):  # OpenRouter reports mid-generation failures inside the choice
        raise ResearchError(
            f"{settings.provider} reported an error in the completion: "
            f"{_excerpt(json.dumps(choice['error']), settings)}"
        )
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):  # some gateways return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if choice.get("finish_reason") == "length":
        raise ResearchError(f"{settings.provider} output was cut off ({token_field} reached)")
    if not content:
        raise ResearchError(f"{settings.provider} returned an empty completion")
    return json.loads(strip_json(content))
