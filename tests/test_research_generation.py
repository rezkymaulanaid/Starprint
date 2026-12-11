import copy

import pytest

import research
from research import RateLimitError, ResearchError, choose_plan_item

PLAN_ITEM = {"id": "barnum", "topic": "Barnum effect", "thesis_angle": "why it feels true"}


def _patch_pacing(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(research.time, "sleep", sleeps.append)
    return sleeps


def _queue(monkeypatch, sample_episode, responses):
    """Replace the Groq call with a scripted list of responses/exceptions."""
    prompts: list[str] = []
    script = list(responses)

    def fake(prompt, api_key, model, **kwargs):
        prompts.append(prompt)
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(research, "_call_groq", fake)
    return prompts


def _good(sample_episode, number):
    return {"thesis": sample_episode["thesis"], "variant": copy.deepcopy(sample_episode["variants"][number - 1])}


def test_three_variants_are_requested_one_by_one_with_pauses(monkeypatch, cfg, sample_episode):
    sleeps = _patch_pacing(monkeypatch)
    prompts = _queue(monkeypatch, sample_episode, [_good(sample_episode, n) for n in (1, 2, 3)])
    episode = research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert len(prompts) == 3
    assert [v["variant"] for v in episode["variants"]] == [1, 2, 3]
    assert episode["thesis"] == sample_episode["thesis"]
    # Free-plan token budget: wait about a minute between requests.
    assert len(sleeps) == 2 and all(s > 50 for s in sleeps)
    assert "ALREADY WRITTEN VARIANTS" in prompts[1]
    assert sample_episode["variants"][0]["title"] in prompts[1]
    assert "THESIS (keep it exactly)" in prompts[1]
    assert "ALREADY WRITTEN VARIANTS" not in prompts[0]


def test_every_short_clip_gets_an_index(monkeypatch, cfg, sample_episode):
    _patch_pacing(monkeypatch)
    responses = [_good(sample_episode, n) for n in (1, 2, 3)]
    for response in responses:
        for clip in response["variant"]["short_clips"]:
            clip.pop("index", None)
    _queue(monkeypatch, sample_episode, responses)
    episode = research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    for variant in episode["variants"]:
        assert [c["index"] for c in variant["short_clips"]] == list(range(1, len(variant["short_clips"]) + 1))


def test_rejected_variant_is_retried_with_feedback(monkeypatch, cfg, sample_episode):
    _patch_pacing(monkeypatch)
    bad = _good(sample_episode, 1)
    bad["variant"]["sources"] = bad["variant"]["sources"][:1]
    prompts = _queue(
        monkeypatch, sample_episode,
        [bad] + [_good(sample_episode, n) for n in (1, 2, 3)],
    )
    episode = research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert len(prompts) == 4
    assert "YOUR PREVIOUS ATTEMPT WAS REJECTED" in prompts[1]
    assert "sources" in prompts[1]
    assert len(episode["variants"]) == 3


def test_too_short_variant_is_rejected(monkeypatch, cfg, sample_episode):
    sleeps = _patch_pacing(monkeypatch)
    short = _good(sample_episode, 1)
    for chapter in short["variant"]["chapters"]:
        chapter["narration"] = "Far too short."
    _queue(monkeypatch, sample_episode, [short, short, short])
    with pytest.raises(ResearchError, match="Variant 1 failed after 3 attempts"):
        research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert len(sleeps) == 2


def test_rate_limit_waits_for_retry_after(monkeypatch, cfg, sample_episode):
    sleeps = _patch_pacing(monkeypatch)
    _queue(
        monkeypatch, sample_episode,
        [RateLimitError("429", retry_after=100)] + [_good(sample_episode, n) for n in (1, 2, 3)],
    )
    research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert sleeps[0] > 100


def test_daily_quota_fails_fast_instead_of_sleeping(monkeypatch, cfg, sample_episode):
    sleeps = _patch_pacing(monkeypatch)
    _queue(monkeypatch, sample_episode, [RateLimitError("tokens per day", retry_after=900)])
    with pytest.raises(ResearchError, match="quota"):
        research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert sleeps == []


def test_model_resolution_prefers_env_then_config(monkeypatch, cfg):
    import os

    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert research._model(cfg) == "openai/gpt-oss-120b"
    assert research._model({"research": {"model": "custom/model"}}) == "custom/model"
    assert research._model({}) == research.DEFAULT_MODEL
    monkeypatch.setenv("GROQ_MODEL", "env/model")
    try:
        assert research._model(cfg) == "env/model"
    finally:
        os.environ.pop("GROQ_MODEL", None)


class _Resp:
    def __init__(self, status, body="", headers=None, json_body=None):
        self.status_code, self.text, self.headers, self._json = status, body, headers or {}, json_body

    def json(self):
        return self._json


def _completion(content, finish="stop"):
    return _Resp(200, json_body={"choices": [{"message": {"content": content}, "finish_reason": finish}]})


def test_call_groq_sends_current_parameters_and_falls_back_without_json_mode(monkeypatch):
    payloads = []
    replies = [_Resp(400, "response_format is not supported"), _completion('{"ok": true}')]

    def fake_post(url, headers, json, timeout):
        payloads.append(dict(json))
        return replies.pop(0)

    monkeypatch.setattr(research.requests, "post", fake_post)
    assert research._call_groq("p", "k", "openai/gpt-oss-120b") == {"ok": True}
    assert "response_format" in payloads[0] and "response_format" not in payloads[1]
    assert payloads[1]["max_completion_tokens"] == 5500
    assert payloads[1]["reasoning_effort"] == "low"
    assert "max_tokens" not in payloads[1]


def test_reasoning_effort_is_only_sent_to_gpt_oss(monkeypatch):
    payloads = []

    def fake_post(url, headers, json, timeout):
        payloads.append(dict(json))
        return _completion("{}")

    monkeypatch.setattr(research.requests, "post", fake_post)
    research._call_groq("p", "k", "qwen/qwen3.6-27b")
    assert "reasoning_effort" not in payloads[0]


def test_call_groq_parses_retry_after_and_413(monkeypatch):
    monkeypatch.setattr(
        research.requests, "post",
        lambda *a, **k: _Resp(429, "slow down", headers={"retry-after": "7.5"}),
    )
    with pytest.raises(RateLimitError) as caught:
        research._call_groq("p", "k", "m")
    assert caught.value.retry_after == 7.5

    monkeypatch.setattr(
        research.requests, "post",
        lambda *a, **k: _Resp(429, "Please try again in 14m22.4s."),
    )
    with pytest.raises(RateLimitError) as caught:
        research._call_groq("p", "k", "m")
    assert abs(caught.value.retry_after - 862.4) < 0.01

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: _Resp(413, "too large"))
    with pytest.raises(RateLimitError, match="tokens-per-minute"):
        research._call_groq("p", "k", "m")


def test_truncated_completion_is_an_error(monkeypatch):
    monkeypatch.setattr(research.requests, "post", lambda *a, **k: _completion('{"a":', finish="length"))
    with pytest.raises(ResearchError, match="cut off"):
        research._call_groq("p", "k", "m")


def test_plan_item_matching_uses_exact_ids():
    plan = {"episodes": [
        {"id": "barnum", "topic": "A", "status": "queued"},
        {"id": "mbti-barnum", "topic": "B", "status": "queued"},
    ]}
    # 'barnum' must not be treated as drafted just because 'mbti-barnum' was.
    assert choose_plan_item(plan, [], skip_ids={"2026-12-14-mbti-barnum"})["id"] == "barnum"
    assert choose_plan_item(plan, [], skip_ids={"2026-12-14-barnum"})["id"] == "mbti-barnum"
    assert choose_plan_item(plan, [], skip_ids={"barnum"})["id"] == "mbti-barnum"
