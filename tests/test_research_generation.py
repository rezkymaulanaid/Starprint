import copy

import pytest

import research
from llm import FatalLLMError, RateLimitError
from research import ResearchError, choose_plan_item

PLAN_ITEM = {"id": "barnum", "topic": "Barnum effect", "thesis_angle": "why it feels true"}


def _patch_pacing(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(research.time, "sleep", sleeps.append)
    return sleeps


def _queue(monkeypatch, sample_episode, responses):
    """Replace the LLM call with a scripted list of responses/exceptions."""
    prompts: list[str] = []
    script = list(responses)

    def fake(prompt, system, settings):
        prompts.append(prompt)
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(research, "chat_json", fake)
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


def test_fatal_provider_errors_are_not_retried(monkeypatch, cfg, sample_episode):
    sleeps = _patch_pacing(monkeypatch)
    prompts = _queue(monkeypatch, sample_episode, [FatalLLMError("Authentication failed (HTTP 401)")])
    with pytest.raises(FatalLLMError, match="401"):
        research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert len(prompts) == 1 and sleeps == []


def test_pause_comes_from_the_provider_preset(monkeypatch, cfg, sample_episode):
    for name in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    sleeps = _patch_pacing(monkeypatch)
    _queue(monkeypatch, sample_episode, [_good(sample_episode, n) for n in (1, 2, 3)])
    paid = copy.deepcopy(cfg)
    paid["research"].update({"provider": "openrouter", "model": "any/model"})
    research.generate_episode(PLAN_ITEM, [], paid, "2026-12-14", api_key="k")
    assert sleeps == []        # paid providers are not slowed down for a free-plan limit


def test_daily_quota_fails_fast_instead_of_sleeping(monkeypatch, cfg, sample_episode):
    sleeps = _patch_pacing(monkeypatch)
    _queue(monkeypatch, sample_episode, [RateLimitError("tokens per day", retry_after=900)])
    with pytest.raises(ResearchError, match="quota"):
        research.generate_episode(PLAN_ITEM, [], cfg, "2026-12-14", api_key="k")
    assert sleeps == []


def test_plan_item_matching_uses_exact_ids():
    plan = {"episodes": [
        {"id": "barnum", "topic": "A", "status": "queued"},
        {"id": "mbti-barnum", "topic": "B", "status": "queued"},
    ]}
    # 'barnum' must not be treated as drafted just because 'mbti-barnum' was.
    assert choose_plan_item(plan, [], skip_ids={"2026-12-14-mbti-barnum"})["id"] == "barnum"
    assert choose_plan_item(plan, [], skip_ids={"2026-12-14-barnum"})["id"] == "mbti-barnum"
    assert choose_plan_item(plan, [], skip_ids={"barnum"})["id"] == "mbti-barnum"
