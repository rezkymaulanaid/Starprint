"""ffmpeg assembly for long-form and Shorts.

Design:
- Each chapter's narration span is covered by moving clips (stock video, Ken
  Burns photos, animated typographic cards).
- Every clip is rendered with a `crossfade` tail; an xfade chain then overlaps
  neighbours by exactly that amount, so the final video lands on the narration
  length without drift.
- Long-form: upload-ready 1920x1080 H.264/AAC, with a sidecar .srt (never burned).
- Shorts: 1080x1920, <=60s, burned word-level .ass captions.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from utils import (
    StarprintError,
    ensure_dirs,
    ffprobe_duration,
    ffprobe_video_size,
    run,
)
from visuals import (
    VisualAsset,
    build_chapter_visual_clips,
    card_clip,
    fetch_visuals,
    make_card,
)

log = logging.getLogger("starprint.build_video")


class BuildError(StarprintError):
    pass


def _segments_for_long(
    variant: dict[str, Any],
    timings: dict[str, Any],
    visual_manifest: dict[str, Any],
    cfg: dict[str, Any],
    work_dir: Path,
) -> list[dict[str, Any]]:
    cfg_video = cfg["video"]
    size = (int(cfg_video["long_form"]["width"]), int(cfg_video["long_form"]["height"]))
    crossfade = float(cfg_video.get("crossfade_seconds", 0.3))
    share = float(cfg_video["long_form"].get("video_share", 0.6))
    visual_by_index = {int(item["index"]): item for item in visual_manifest.get("chapters", [])}

    spans: list[tuple[str, float, dict[str, Any] | None]] = []
    chapters = timings["chapters"]
    for i, chapter in enumerate(chapters):
        start = float(chapter["start"])
        end = float(chapters[i + 1]["start"]) if i + 1 < len(chapters) else None
        if end is None:
            outro = timings.get("outro")
            end = float(outro["start"]) if outro else start + float(chapter["duration"])
        spans.append((chapter["heading"], end - start, visual_by_index.get(int(chapter["index"]))))

    outro = timings.get("outro")
    if outro:
        spans.append(("Outro", float(outro["duration"]), visual_by_index.get(len(chapters))))

    segments: list[dict[str, Any]] = []
    for heading, span, visuals in spans:
        if span <= 0.2:
            continue
        if visuals is None:
            palette = json.loads((Path(__file__).resolve().parent.parent / "assets" / "palette.json").read_text(encoding="utf-8"))
            card_path = make_card(
                heading, work_dir / f"fallback_{len(segments):02d}.jpg",
                size=size, palette=palette, kind="chapter",
                label="Outro" if heading == "Outro" else "",
            )
            out_path = work_dir / f"fallback_{len(segments):02d}.mp4"
            card_clip(card_path, out_path, duration=span + crossfade, size=size, fps=int(cfg_video.get("fps", 30)))
            segments.append(
                {
                    "path": str(out_path), "base_duration": span, "duration": span + crossfade,
                    "type": "card", "provider": "pillow",
                }
            )
            continue
        clips = build_chapter_visual_clips(
            visuals,
            duration=span,
            size=size,
            cfg=cfg,
            out_dir=work_dir,
            prefix=f"long_{len(segments):03d}",
            video_share=share,
        )
        for clip in clips:
            clip["base_duration"] = float(clip["duration"])
            clip["duration"] = float(clip["duration"]) + crossfade
        segments.extend(clips)
    if not segments:
        raise BuildError("No video segments were produced for the long-form timeline")
    return segments


def _segments_for_short(
    variant: dict[str, Any],
    clip: dict[str, Any],
    visual_manifest: dict[str, Any],
    cfg: dict[str, Any],
    work_dir: Path,
    clip_index: int,
) -> list[dict[str, Any]]:
    cfg_video = cfg["video"]
    size = (int(cfg_video["short"]["width"]), int(cfg_video["short"]["height"]))
    crossfade = float(cfg_video.get("crossfade_seconds", 0.3))
    share = float(cfg_video["short"].get("video_share", 0.8))
    chapters = visual_manifest.get("chapters", [])
    if not chapters:
        raise BuildError("No visual chapters available for the Short")
    visual = chapters[(clip_index - 1) % len(chapters)]
    clips = build_chapter_visual_clips(
        visual,
        duration=float(clip["duration"]),
        size=size,
        cfg=cfg,
        out_dir=work_dir,
        prefix=f"short_{clip_index:02d}",
        video_share=share,
    )
    for segment in clips:
        segment["base_duration"] = float(segment["duration"])
        segment["duration"] = float(segment["duration"]) + crossfade
    return clips


def xfade_offsets(base_durations: list[float], crossfade: float) -> list[float]:
    """Offsets for an xfade chain.

    Each rendered clip has `base + crossfade` seconds. After k transitions the
    output length is `sum(base[:k+1]) + crossfade`, so transition k starts at
    `sum(base[:k])`. The final extra `crossfade` tail is trimmed at mux time.
    """
    offsets: list[float] = []
    cumulative = 0.0
    for duration in base_durations[:-1]:
        cumulative += float(duration)
        offsets.append(round(cumulative, 3))
    return offsets


def _xfade_concat(
    segments: list[dict[str, Any]], out_path: Path, crossfade: float, preset: str = "veryfast"
) -> Path:
    if len(segments) == 1:
        run(["cp", segments[0]["path"], str(out_path)], label="copy single segment")
        return out_path
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for segment in segments:
        cmd += ["-i", segment["path"]]
    filters: list[str] = []
    for i in range(len(segments)):
        # xfade requires identical frame rate *and* timebase on both inputs;
        # stock clips, Ken Burns clips and cards can otherwise disagree.
        filters.append(f"[{i}:v]fps=30,settb=1/30,format=yuv420p[n{i}]")
    offsets = xfade_offsets([float(s["base_duration"]) for s in segments], crossfade)
    prev = "n0"
    for i, offset in enumerate(offsets, start=1):
        label = f"v{i}"
        filters.append(
            f"[{prev}][n{i}]xfade=transition=fade:duration={crossfade:.3f}:offset={offset:.3f}[{label}]"
        )
        prev = label
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", f"[{prev}]", "-an",
        "-c:v", "libx264", "-preset", preset, "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    log.info("Crossfading %d segments (%.0fs of footage)", len(segments), sum(s["base_duration"] for s in segments))
    run(cmd, label="ffmpeg(xfade)", timeout=3600)
    return out_path


def _mux(
    video: Path,
    narration: Path,
    out_path: Path,
    *,
    duration: float,
    cfg: dict[str, Any],
    ass_path: Path | None = None,
    music: Path | None = None,
    work_dir: Path | None = None,
) -> Path:
    fps = int(cfg["video"].get("fps", 30))
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-i", str(narration)]
    has_music = music is not None and music.exists()
    if has_music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
    filters: list[str] = []
    if ass_path is not None:
        escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")
        fonts_dir = (Path(__file__).resolve().parent.parent / "assets" / "fonts").as_posix()
        filters.append(
            f"[0:v]ass=filename='{escaped}':fontsdir='{fonts_dir}',fps={fps},format=yuv420p[vout]"
        )

    if has_music:
        gain = float(cfg["audio"].get("music_gain_db", -24))
        filters.append(
            f"[2:a]volume={gain}dB,afade=t=in:st=0:d=1.0,afade=t=out:st={max(0.0, duration - 1.5):.2f}:d=1.5[music]"
        )
        filters.append("[1:a][music]amix=inputs=2:duration=first:normalize=0[aout]")
    else:
        filters.append("[1:a]anull[aout]")

    cmd += ["-filter_complex", ";".join(filters)]
    if ass_path is not None:
        cmd += ["-map", "[vout]"]
    else:
        # Long-form has no burned captions, so keep the encoded video untouched.
        cmd += ["-map", "0:v:0"]
    cmd += ["-map", "[aout]"]

    if ass_path is not None:
        cmd += ["-c:v", "libx264", "-preset", str(cfg["video"].get("x264_preset", "veryfast")), "-crf", "20"]
    else:
        cmd += ["-c:v", "copy"]

    cmd += [
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", f"{duration:.3f}", "-shortest", "-movflags", "+faststart",
        str(out_path),
    ]
    run(cmd, label="ffmpeg(mux)", timeout=3600)
    return out_path


def build_long_form(
    episode: dict[str, Any],
    variant: dict[str, Any],
    out_dir: str | Path,
    cfg: dict[str, Any],
    *,
    offline: bool = False,
    subtitle_path: Path | None = None,
    visual_dir: Path | None = None,
) -> Path:
    out = Path(out_dir)
    work = out / "work_long"
    ensure_dirs(work)
    timings = json.loads((out / "timings.json").read_text(encoding="utf-8"))
    visual_root = visual_dir or (out / "visuals_long")
    visuals_path = visual_root / "manifest.json"
    if not visuals_path.exists():
        log.info("Visual manifest missing; fetching visuals now")
        fetch_visuals(variant, visual_root, cfg, video_type="long", offline=offline)
    visual_manifest = json.loads(visuals_path.read_text(encoding="utf-8"))

    segments = _segments_for_long(variant, timings, visual_manifest, cfg, work)
    silent_video = work / "timeline.mp4"
    _xfade_concat(
        segments, silent_video, float(cfg["video"].get("crossfade_seconds", 0.3)),
        preset=str(cfg["video"].get("x264_preset", "veryfast")),
    )

    music = cfg["audio"].get("music_file")
    music_path = Path(music) if music else None
    target = out / f"{episode['episode_id']}-variant-{variant['variant']}.mp4"
    _mux(
        silent_video, Path(timings["narration"]), target,
        duration=float(timings["total_duration"]), cfg=cfg,
        ass_path=subtitle_path if subtitle_path and subtitle_path.suffix == ".ass" else None,
        music=music_path, work_dir=work,
    )
    _validate_output(target, cfg, video_type="long")
    log.info("Long-form ready: %s (%.1fs)", target, ffprobe_duration(target))
    return target


def build_short(
    episode: dict[str, Any],
    variant: dict[str, Any],
    clip_index: int,
    out_dir: str | Path,
    cfg: dict[str, Any],
    *,
    offline: bool = False,
    ass_path: Path | None = None,
    visual_dir: Path | None = None,
) -> Path:
    out = Path(out_dir)
    work = out / f"work_short_{clip_index:02d}"
    ensure_dirs(work)
    timings = json.loads((out / "timings.json").read_text(encoding="utf-8"))
    clips = timings.get("clips", [])
    if not (1 <= clip_index <= len(clips)):
        raise BuildError(f"Short clip {clip_index} not found; available: {len(clips)}")
    clip = clips[clip_index - 1]
    if float(clip["duration"]) > float(cfg["video"]["short"].get("max_seconds", 60)):
        raise BuildError(
            f"Short clip {clip_index} is {clip['duration']:.1f}s; over the "
            f"{cfg['video']['short']['max_seconds']}s limit"
        )

    visuals_path = (visual_dir or (out / "visuals_short")) / "manifest.json"
    if not visuals_path.exists():
        fetch_visuals(variant, visual_dir or (out / "visuals_short"), cfg, video_type="short", offline=offline)
    visual_manifest = json.loads(visuals_path.read_text(encoding="utf-8"))

    segments = _segments_for_short(variant, clip, visual_manifest, cfg, work, clip_index)
    silent_video = work / "timeline.mp4"
    _xfade_concat(
        segments, silent_video, float(cfg["video"].get("crossfade_seconds", 0.3)),
        preset=str(cfg["video"].get("x264_preset", "veryfast")),
    )

    music = cfg["audio"].get("music_file")
    music_path = Path(music) if music else None
    target = out / f"short_{clip_index:02d}.mp4"
    _mux(
        silent_video, Path(clip["audio"]), target,
        duration=float(clip["duration"]), cfg=cfg,
        ass_path=ass_path, music=music_path, work_dir=work,
    )
    _validate_output(target, cfg, video_type="short")
    log.info("Short ready: %s (%.1fs)", target, ffprobe_duration(target))
    return target


def _validate_output(path: Path, cfg: dict[str, Any], *, video_type: str) -> None:
    duration = ffprobe_duration(path)
    width, height = ffprobe_video_size(path)
    if video_type == "long":
        expected = (int(cfg["video"]["long_form"]["width"]), int(cfg["video"]["long_form"]["height"]))
        minimum = float(cfg["video"]["long_form"].get("min_seconds", 480))
        if duration < minimum:
            raise BuildError(f"Long-form is only {duration:.1f}s; expected at least {minimum:.0f}s")
        maximum = float(cfg["video"]["long_form"].get("max_seconds", 0) or 0)
        if maximum and duration > maximum:
            log.warning(
                "Long-form is %.1fs, above the configured max_seconds=%.0f (not blocking)",
                duration, maximum,
            )
    else:
        expected = (int(cfg["video"]["short"]["width"]), int(cfg["video"]["short"]["height"]))
        maximum = float(cfg["video"]["short"].get("max_seconds", 60))
        if duration > maximum + 0.5:
            raise BuildError(f"Short is {duration:.1f}s; over {maximum:.0f}s")
        if duration < float(cfg["video"]["short"].get("min_seconds", 15)):
            raise BuildError(f"Short is only {duration:.1f}s; too short")
    if (width, height) != expected:
        raise BuildError(f"Output is {width}x{height}, expected {expected[0]}x{expected[1]}")
    # Catch a silently broken visual track.
    if duration <= 0:
        raise BuildError("Output duration is zero")
