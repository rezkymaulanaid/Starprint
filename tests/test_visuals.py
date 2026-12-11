import copy

import pytest
from PIL import Image

import visuals
from visuals import (
    VisualAsset,
    _best_pixabay_video,
    _extension,
    fetch_visuals,
    search_openverse,
    search_pixabay_photos,
    search_pixabay_videos,
    search_unsplash,
)
from utils import VisualError, load_config


def test_providers_without_keys_are_skipped(monkeypatch, cfg):
    for name in ("PIXABAY_API_KEY", "UNSPLASH_ACCESS_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert search_pixabay_videos(["calm"], "horizontal", cfg) == []
    assert search_pixabay_photos(["calm"], "horizontal", cfg) == []
    assert search_unsplash(["calm"], "horizontal", cfg) == []


def test_best_pixabay_video_prefers_medium():
    videos = {
        "large": {"url": "large.mp4"},
        "medium": {"url": "medium.mp4"},
        "small": {"url": "small.mp4"},
    }
    assert _best_pixabay_video(videos)["url"] == "medium.mp4"
    assert _best_pixabay_video({"small": {"url": "small.mp4"}})["url"] == "small.mp4"
    assert _best_pixabay_video({}) is None


def test_extension_detection():
    assert _extension("https://x.test/a.jpg?x=1") == ".jpg"
    assert _extension("https://x.test/download", "video/mp4") == ".mp4"
    assert _extension("https://x.test/thing") == ".bin"


def test_all_providers_failing_raises(monkeypatch, cfg, tmp_path):
    monkeypatch.setattr(visuals, "resolve_asset", lambda *a, **k: None)
    variant = {
        "chapters": [
            {
                "heading": "One",
                "card_text": "A card",
                "visual_brief": "chapter",
                "pixabay_video_keywords": ["calm"],
                "pixabay_photo_keywords": ["calm"],
            }
        ]
    }
    with pytest.raises(VisualError, match="No stock visuals"):
        fetch_visuals(variant, tmp_path / "vis", cfg, video_type="long", offline=False)


def test_fetch_writes_manifest_and_credits(monkeypatch, cfg, tmp_path):
    photo = tmp_path / "fake.jpg"
    Image.new("RGB", (800, 600), (30, 40, 60)).save(photo)
    calls = {"n": 0}

    def fake_resolve(keywords, *, kind, **kwargs):
        calls["n"] += 1
        return VisualAsset(
            kind=kind,
            path=str(photo),
            provider="fake_provider",
            keywords=", ".join(keywords),
            credit="Photo by Test on Test",
            license="CC0",
            source_url="https://example.test/photo",
            width=800,
            height=600,
        )

    monkeypatch.setattr(visuals, "resolve_asset", fake_resolve)
    variant = {
        "chapters": [
            {
                "heading": "One",
                "card_text": "A card",
                "visual_brief": "chapter",
                "pixabay_video_keywords": ["calm"],
                "pixabay_photo_keywords": ["calm"],
            }
        ]
    }
    manifest = fetch_visuals(variant, tmp_path / "vis", cfg, video_type="long", offline=False)
    assert (tmp_path / "vis" / "manifest.json").exists()
    assert (tmp_path / "vis" / "credits.json").exists()
    assert manifest["stock_assets"] >= 1
    assert manifest["credits"][0]["provider"] == "fake_provider"
    assert calls["n"] >= 2
