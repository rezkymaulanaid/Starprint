import copy

import pytest

from research import DISCLAIMER, ResearchError, choose_plan_item, validate_episode
from utils import episode_word_count


def test_sample_episode_is_valid(sample_episode, cfg):
    validate_episode(sample_episode, cfg, [])
    assert len(sample_episode["variants"]) == 3
    for variant in sample_episode["variants"]:
        assert 5 <= len(variant["chapters"]) <= 7
        assert episode_word_count(variant) >= 1000


def test_missing_sources_rejected(sample_episode, cfg):
    data = copy.deepcopy(sample_episode)
    data["variants"][0]["sources"] = data["variants"][0]["sources"][:1]
    with pytest.raises(ResearchError, match="at least 2 sources"):
        validate_episode(data, cfg, [])


def test_missing_disclaimer_rejected(sample_episode, cfg):
    data = copy.deepcopy(sample_episode)
    data["variants"][0]["description"] = data["variants"][0]["description"].replace(DISCLAIMER, "")
    with pytest.raises(ResearchError, match="disclaimer"):
        validate_episode(data, cfg, [])


def test_wrong_variant_count_rejected(sample_episode, cfg):
    data = copy.deepcopy(sample_episode)
    data["variants"] = data["variants"][:2]
    with pytest.raises(ResearchError, match="exactly 3 variants"):
        validate_episode(data, cfg, [])


def test_forbidden_promise_rejected(sample_episode, cfg):
    data = copy.deepcopy(sample_episode)
    data["variants"][1]["hook"] = "This test will guarantee you a perfect match."
    with pytest.raises(ResearchError, match="forbidden"):
        validate_episode(data, cfg, [])


def test_duplicate_published_title_rejected(sample_episode, cfg):
    history = [{"title": sample_episode["variants"][0]["title"], "thesis": "something else"}]
    with pytest.raises(ResearchError, match="repeats a published episode"):
        validate_episode(sample_episode, cfg, history)


def test_choose_plan_item_skips_published_and_drafted():
    plan = {
        "episodes": [
            {"id": "a", "topic": "Alpha", "status": "queued"},
            {"id": "b", "topic": "Beta", "status": "queued"},
        ]
    }
    history = [{"topic": "alpha"}]
    item = choose_plan_item(plan, history)
    assert item["id"] == "b"
    with pytest.raises(ResearchError):
        choose_plan_item(plan, history, skip_ids={"2026-01-01-b"})
    with pytest.raises(ResearchError):
        choose_plan_item(plan, history, skip_ids={"2026-01-01-b", "2026-01-01-a"})


def test_episode_id_override_keeps_schema(sample_episode, cfg):
    data = copy.deepcopy(sample_episode)
    data["episode_id"] = "test-id"
    validate_episode(data, cfg, [])


def test_missing_groq_key_requires_explicit_offline(monkeypatch, cfg):
    from research import generate_episode

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    plan_item = {"id": "demo", "topic": "Demo", "series": "Test", "thesis_angle": "angle"}
    with pytest.raises(ResearchError, match="GROQ_API_KEY"):
        generate_episode(plan_item, [], cfg, "2026-12-01", offline=False, api_key=None)
