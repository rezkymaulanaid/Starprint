from pathlib import Path

import pytest

import build_video
import visuals
from build_video import xfade_offsets
from visuals import VisualAsset


def test_xfade_offsets_are_cumulative_base_durations():
    assert xfade_offsets([10.0, 7.0, 5.0], 0.3) == [10.0, 17.0]


def test_xfade_offsets_single_segment():
    assert xfade_offsets([10.0], 0.3) == []


def test_xfade_offsets_empty():
    assert xfade_offsets([], 0.3) == []


def _fake_render(src, out, **kwargs):
    Path(out).write_bytes(b"fake")
    return Path(out)


@pytest.fixture()
def chapter_visual(tmp_path):
    video = tmp_path / "video.mp4"
    photo = tmp_path / "photo.jpg"
    card = tmp_path / "card.jpg"
    for path in (video, photo, card):
        path.write_bytes(b"fake")
    return {
        "heading": "A chapter",
        "videos": [
            VisualAsset(kind="video", path=str(video), provider="test", duration=20.0).as_dict()
        ],
        "photos": [
            VisualAsset(kind="photo", path=str(photo), provider="test").as_dict()
        ],
        "card": VisualAsset(kind="card", path=str(card), provider="pillow").as_dict(),
    }


def test_chapter_clips_cover_duration_and_limit_shot_length(monkeypatch, cfg, chapter_visual, tmp_path):
    monkeypatch.setattr(visuals, "stock_video_clip", _fake_render)
    monkeypatch.setattr(visuals, "ken_burns_clip", _fake_render)
    monkeypatch.setattr(visuals, "card_clip", _fake_render)
    clips = build_video.build_chapter_visual_clips(
        chapter_visual,
        duration=21.0,
        size=(640, 360),
        cfg=cfg,
        out_dir=tmp_path,
        prefix="test",
        video_share=0.6,
    )
    total = sum(clip["duration"] for clip in clips)
    assert abs(total - 21.0) < 0.01
    limit = float(cfg["video"]["segment_seconds"]) + 0.001
    assert all(clip["duration"] <= limit for clip in clips)
    assert clips[0]["type"] == "card"
    assert any(clip["type"] == "video" for clip in clips)


def test_short_ratio_prefers_video(monkeypatch, cfg, chapter_visual, tmp_path):
    monkeypatch.setattr(visuals, "stock_video_clip", _fake_render)
    monkeypatch.setattr(visuals, "ken_burns_clip", _fake_render)
    monkeypatch.setattr(visuals, "card_clip", _fake_render)
    clips = build_video.build_chapter_visual_clips(
        chapter_visual,
        duration=30.0,
        size=(360, 640),
        cfg=cfg,
        out_dir=tmp_path,
        prefix="short",
        video_share=0.8,
    )
    kinds = [clip["type"] for clip in clips[1:]]
    assert kinds.count("video") > kinds.count("photo")
