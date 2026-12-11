from datetime import date

import pytest

from utils import ConfigError, is_publish_day, load_config, slugify, word_count


def test_slugify_handles_unicode_and_punctuation():
    assert slugify("Why MBTI feels 'uncanny' — really?") == "why-mbti-feels-uncanny-really"
    assert slugify("") == "episode"


def test_word_count_ignores_punctuation():
    assert word_count("Hello, world! It's 2026.") == 4


def test_config_has_required_sections(cfg):
    for section in ("channel", "schedule", "video", "audio", "visuals", "paths"):
        assert section in cfg
    assert cfg["channel"]["category_id"] == "27"
    assert cfg["video"]["long_form"]["width"] == 1920
    assert cfg["video"]["short"]["height"] == 1920


def test_publish_day_matching(cfg):
    monday = date(2026, 12, 14)
    tuesday = date(2026, 12, 15)
    assert is_publish_day(cfg, monday, "long") is True
    assert is_publish_day(cfg, tuesday, "long") is False
    assert is_publish_day(cfg, tuesday, "short") is True


def test_missing_config_raises(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("channel: {name: Starprint}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)
