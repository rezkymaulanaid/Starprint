import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import build_video
import captions
import main
import thumbnail
import tts
import visuals
from utils import ConfigError, load_config, load_dotenv, word_count

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


# ---- small text helpers ---------------------------------------------------

def test_word_count_handles_curly_apostrophes_and_accents():
    assert word_count("don't") == 1
    assert word_count("don\u2019t") == 1
    assert word_count("na\u00efve caf\u00e9") == 2


def test_dotenv_supports_export_comments_and_quotes(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        'export SP_T_A=abc # note\nSP_T_B="x # y"\nSP_T_C=\'q\'\nSP_T_D=plain\n', encoding="utf-8"
    )
    keys = ("SP_T_A", "SP_T_B", "SP_T_C", "SP_T_D")
    try:
        load_dotenv(path)
        assert [os.environ[k] for k in keys] == ["abc", "x # y", "q", "plain"]
    finally:
        for key in keys:
            os.environ.pop(key, None)


def test_config_requires_paths_section(tmp_path, root):
    text = (root / "config.yaml").read_text(encoding="utf-8")
    broken = tmp_path / "config.yaml"
    broken.write_text(re.sub(r"(?m)^paths:.*?(?=^\S|\Z)", "", text, flags=re.S), encoding="utf-8")
    with pytest.raises(ConfigError, match="paths"):
        load_config(broken)


def test_hashtags_come_from_the_variant_and_keep_acronyms():
    variant = {"tags": ["MBTI", "life path number", "Shorts", "zodiac signs"]}
    assert main._hashtags(variant) == "#Shorts #MBTI #LifePathNumber"
    assert main._hashtags({}) == "#Shorts"


def test_short_title_never_loses_the_shorts_suffix():
    title = main._short_title("x" * 300)
    assert len(title) <= 100 and title.endswith("#Shorts")
    assert main._short_title("Hello") == "Hello #Shorts"


def test_approved_variant_comes_from_history():
    history = [
        {"episode_id": "e1", "type": "long_form", "variant": 3},
        {"episode_id": "e2", "type": "long_form", "variant": 2},
    ]
    assert main._approved_variant_number(history, "e1") == 3
    assert main._approved_variant_number(history, "missing") == 1


def test_expire_unanswered_releases_topics(monkeypatch, tmp_path, cfg):
    import approve

    episodes = tmp_path / cfg["paths"].get("episodes_dir", "content/episodes")
    episodes.mkdir(parents=True)
    (episodes / "2026-12-07-a.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(approve, "expire_stale_issues", lambda: (["2026-12-07-a"], []))
    assert main._expire_unanswered(cfg) is False
    assert not (episodes / "2026-12-07-a.json").exists()
    monkeypatch.setattr(approve, "expire_stale_issues", lambda: ([], ["2026-12-14-b"]))
    assert main._expire_unanswered(cfg) is True


def test_karaoke_words_start_white_and_fill_with_the_warm_accent():
    style = next(l for l in captions.ASS_HEADER.splitlines() if l.startswith("Style:"))
    fields = style.split(",")
    assert fields[3] == "&H006BB8FF"   # PrimaryColour: reached after the \kf sweep (#FFB86B)
    assert fields[4] == "&H00FFFFFF"   # SecondaryColour: before the sweep (was bright red)


def test_thumbnail_wrap_fallback_keeps_phrases_on_lines():
    from PIL import Image, ImageDraw

    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    _, lines = thumbnail._wrap_fit(draw, "word " * 40, 400, 60, min_size=40)
    assert len(lines) == 3
    assert all(" " in line for line in lines)


def test_only_the_requested_short_clip_is_narrated(cfg, sample_episode, tmp_path):
    variant = sample_episode["variants"][0]
    manifest = tts.synthesize_shorts(variant, tmp_path, cfg, offline=True, only_index=2)
    first, second = manifest["clips"][0], manifest["clips"][1]
    assert first["synthesised"] is False and "audio" not in first
    assert second["duration"] > 0 and Path(second["audio"]).exists()
    assert not (tmp_path / "audio" / "short_01.mp3").exists()


def test_long_form_over_max_seconds_only_warns(monkeypatch, cfg, tmp_path, caplog):
    monkeypatch.setattr(build_video, "ffprobe_duration", lambda p: 900.0)
    size = (cfg["video"]["long_form"]["width"], cfg["video"]["long_form"]["height"])
    monkeypatch.setattr(build_video, "ffprobe_video_size", lambda p: size)
    with caplog.at_level("WARNING"):
        build_video._validate_output(tmp_path / "x.mp4", cfg, video_type="long")
    assert "max_seconds" in caplog.text


# ---- real ffmpeg: the bugs the mocked tests could not see -------------------

def _noise_jpg(path: Path, size=(640, 360)):
    from PIL import Image

    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(path, quality=90)
    return path


def _duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(out)


@needs_ffmpeg
def test_chapter_clips_join_into_a_timeline_as_long_as_the_narration(cfg, tmp_path):
    """Regression: the opening card was a 1-frame JPEG and clips lacked the
    crossfade tail, so the xfade chain collapsed (a 40s Short came out 7s)."""
    small = json.loads(json.dumps(cfg))
    small["video"]["fps"] = 10
    card = _noise_jpg(tmp_path / "card.jpg")
    photo = _noise_jpg(tmp_path / "photo.jpg")
    video = tmp_path / "stock.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10",
         "-t", "5", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    chapter = {
        "heading": "Chapter",
        "videos": [visuals.VisualAsset(kind="video", path=str(video), provider="t", duration=5.0).as_dict()],
        "photos": [visuals.VisualAsset(kind="photo", path=str(photo), provider="t").as_dict()],
        "card": visuals.VisualAsset(kind="card", path=str(card), provider="pillow").as_dict(),
    }
    segments = []
    for number, span in enumerate((14.0, 11.0), 1):
        clips = build_video.build_chapter_visual_clips(
            chapter, duration=span, size=(320, 180), cfg=small, out_dir=tmp_path,
            prefix=f"c{number}", video_share=0.5,
        )
        assert clips[0]["path"].endswith(".mp4")          # the card is a real clip now
        segments += [{"path": c["path"], "base_duration": c["duration"]} for c in clips]
    out = tmp_path / "timeline.mp4"
    build_video._xfade_concat(segments, out, 0.3, preset="ultrafast")
    expected = 14.0 + 11.0 + 0.3   # narration plus the final crossfade tail (trimmed at mux)
    assert abs(_duration(out) - expected) < 0.3


@needs_ffmpeg
def test_ken_burns_keeps_moving_until_the_last_frame(tmp_path):
    """Regression: the zoom hit its cap after ~5s of an 8s clip and froze."""
    from PIL import Image, ImageChops, ImageStat

    image = _noise_jpg(tmp_path / "noise.jpg")
    clip = tmp_path / "kb.mp4"
    visuals.ken_burns_clip(image, clip, duration=8.0, size=(160, 90), fps=30)

    def frame(t: float) -> "Image.Image":
        png = tmp_path / f"f{t}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", str(clip), "-frames:v", "1", str(png)],
            check=True,
        )
        return Image.open(png).convert("L")

    late = ImageStat.Stat(ImageChops.difference(frame(5.8), frame(7.6))).mean[0]
    assert late > 3.0
