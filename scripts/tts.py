"""Narration synthesis with edge-tts and word-level timing capture.

We request explicit `WordBoundary` metadata from edge-tts (the version is pinned in
requirements.txt); offsets arrive in 100-nanosecond ticks.

Every chapter is synthesised separately, then concatenated with small silence
gaps so the final timeline can be reconstructed exactly. Retries use exponential
backoff (3 attempts). `--offline` produces silent placeholder audio + synthetic
timings so the rest of the pipeline can be tested without network access.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from utils import StarprintError, ensure_dirs, ffprobe_duration, run, word_count, write_json

log = logging.getLogger("starprint.tts")

TICKS_PER_SECOND = 10_000_000
CHAPTER_GAP_SECONDS = 0.35
OUTRO_GAP_SECONDS = 0.55


@dataclass
class WordTiming:
    word: str
    start: float
    end: float

    def as_dict(self) -> dict[str, Any]:
        return {"word": self.word, "start": round(self.start, 3), "end": round(self.end, 3)}


class TTSError(StarprintError):
    pass


def _fallback_words(text: str, duration: float) -> list[WordTiming]:
    """Evenly distribute words across a known duration (offline mode only)."""
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return []
    per = duration / len(tokens)
    return [
        WordTiming(word=token, start=i * per, end=(i + 1) * per)
        for i, token in enumerate(tokens)
    ]


def _silent_mp3(text: str, out_path: Path, voice: str) -> tuple[float, list[WordTiming]]:
    """Generate silence with a duration estimated from speech rate (offline only)."""
    duration = max(2.0, word_count(text) / 2.42)
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
            "-t", f"{duration:.3f}", "-q:a", "9", "-acodec", "libmp3lame",
            str(out_path),
        ],
        label="ffmpeg(offline tts)",
    )
    log.warning("Offline TTS: wrote %.1fs of silence for %s", duration, out_path.name)
    return duration, _fallback_words(text, duration)


async def _stream_tts(
    text: str, voice: str, out_path: Path, rate: str = "+0%"
) -> tuple[float, list[WordTiming]]:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice, boundary="WordBoundary", rate=rate)
    audio = bytearray()
    words: list[WordTiming] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            start = float(chunk["offset"]) / TICKS_PER_SECOND
            duration = float(chunk["duration"]) / TICKS_PER_SECOND
            words.append(WordTiming(str(chunk["text"]), start, start + duration))
    if not audio:
        raise TTSError(f"edge-tts returned no audio for: {text[:60]!r}")
    out_path.write_bytes(bytes(audio))
    duration = ffprobe_duration(out_path)
    # Guard: some endpoints stop emitting boundaries. Rather than burn captions
    # that drift, fall back to proportional timings over the real audio length.
    if not words or abs(words[-1].end - duration) > max(3.0, duration * 0.25):
        log.warning("Word boundaries missing or inconsistent; using proportional timings")
        words = _fallback_words(text, duration)
    return duration, words


def synthesize_chunk(
    text: str,
    voice: str,
    out_path: Path,
    *,
    offline: bool = False,
    rate: str = "+0%",
    attempts: int = 3,
) -> tuple[float, list[WordTiming]]:
    ensure_dirs(out_path.parent)
    if offline:
        return _silent_mp3(text, out_path, voice)

    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return asyncio.run(_stream_tts(text, voice, out_path, rate))
        except Exception as exc:  # noqa: BLE001 - network stack is messy
            last = exc
            if out_path.exists():
                out_path.unlink()
            if attempt == attempts:
                break
            delay = 1.5 * (2 ** (attempt - 1))
            log.warning(
                "edge-tts failed (attempt %d/%d): %s -- retrying in %.1fs",
                attempt, attempts, exc, delay,
            )
            import time

            time.sleep(delay)
    raise TTSError(f"edge-tts failed after {attempts} attempts: {last}") from last


def _to_wav(src: Path, dst: Path) -> None:
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dst),
        ],
        label="ffmpeg(tts->wav)",
    )


def _silence_wav(seconds: float, dst: Path) -> None:
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
            "-t", f"{seconds:.3f}", "-c:a", "pcm_s16le", str(dst),
        ],
        label="ffmpeg(silence)",
    )


def _concat_wavs(parts: list[Path], dst: Path) -> None:
    list_file = dst.with_suffix(".concat.txt")
    list_file.write_text(
        "\n".join(f"file '{part.resolve()}'" for part in parts) + "\n", encoding="utf-8"
    )
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c", "copy", str(dst),
        ],
        label="ffmpeg(concat narration)",
    )
    list_file.unlink(missing_ok=True)


def _join_words(parts: list[tuple[float, list[WordTiming]]]) -> list[WordTiming]:
    joined: list[WordTiming] = []
    offset = 0.0
    for duration, words in parts:
        for word in words:
            joined.append(WordTiming(word.word, word.start + offset, word.end + offset))
        offset += duration
    return joined


def synthesize_episode(
    episode: dict[str, Any],
    variant: dict[str, Any],
    out_dir: str | Path,
    cfg: dict[str, Any],
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Synthesise a long-form variant (chapters + outro) and every short clip."""
    out = Path(out_dir)
    audio_dir = out / "audio"
    ensure_dirs(audio_dir)

    voice = cfg["audio"].get("narrator_voice", "en-US-AriaNeural")
    rate = str(cfg["audio"].get("rate", "+0%"))
    chapters = variant.get("chapters", [])
    chapter_audio: list[tuple[Path, float, list[WordTiming]]] = []
    total = 0.0

    for idx, chapter in enumerate(chapters, 1):
        text = str(chapter.get("narration", "")).strip()
        if not text:
            raise TTSError(f"Chapter {idx} has no narration")
        mp3 = audio_dir / f"chapter_{idx:02d}.mp3"
        duration, words = synthesize_chunk(text, voice, mp3, offline=offline, rate=rate)
        total += duration
        chapter_audio.append((mp3, duration, words))
        log.info("Chapter %02d narrated: %.1fs, %d words", idx, duration, len(words))
        if idx < len(chapters):
            total += CHAPTER_GAP_SECONDS

    outro_text = str(variant.get("outro", "")).strip()
    if outro_text:
        outro_mp3 = audio_dir / "outro.mp3"
        outro_duration, outro_words = synthesize_chunk(
            outro_text, voice, outro_mp3, offline=offline, rate=rate
        )
        total += OUTRO_GAP_SECONDS
        chapter_audio.append((outro_mp3, outro_duration, outro_words))

    # Build the continuous narration track, inserting silence between parts.
    wav_parts: list[Path] = []
    body: list[dict[str, Any]] = []
    cursor = 0.0

    for i, (mp3, duration, words) in enumerate(chapter_audio):
        if i > 0:
            gap = OUTRO_GAP_SECONDS if i == len(chapters) else CHAPTER_GAP_SECONDS
            silence = audio_dir / f"gap_{i:02d}.wav"
            _silence_wav(gap, silence)
            wav_parts.append(silence)
            cursor += gap
        wav = audio_dir / f"part_{i:02d}.wav"
        _to_wav(mp3, wav)
        wav_parts.append(wav)
        offset = cursor
        is_outro = i >= len(chapters)
        body.append(
            {
                "index": i + 1,
                "heading": "Outro" if is_outro else chapters[i].get("heading", f"Chapter {i + 1}"),
                "is_outro": is_outro,
                "start": round(offset, 3),
                "duration": round(duration, 3),
                "words": [w.as_dict() for w in words],
            }
        )
        cursor += duration

    narration_wav = out / "narration.wav"
    _concat_wavs(wav_parts, narration_wav)
    actual = ffprobe_duration(narration_wav)
    if abs(actual - cursor) > 1.0:
        log.warning("Narration duration drift: expected %.2fs, ffprobe says %.2fs", cursor, actual)
    total = actual

    # Shorts: each clip gets its own audio + timings.
    clips: list[dict[str, Any]] = []
    for idx, clip in enumerate(variant.get("short_clips", []), 1):
        text = f"{clip.get('hook', '')} {clip.get('narration', '')}".strip()
        mp3 = audio_dir / f"short_{idx:02d}.mp3"
        duration, words = synthesize_chunk(text, voice, mp3, offline=offline, rate=rate)
        clips.append(
            {
                "index": idx,
                "hook": clip.get("hook", ""),
                "narration": clip.get("narration", ""),
                "caption_style": clip.get("caption_style", "bold_center"),
                "audio": str(mp3),
                "duration": round(duration, 3),
                "words": [w.as_dict() for w in words],
            }
        )
        log.info("Short clip %d narrated: %.1fs", idx, duration)

    manifest = {
        "voice": voice,
        "offline": offline,
        "narration": str(narration_wav),
        "total_duration": round(total, 3),
        "chapters": [item for item in body if not item.get("is_outro")],
        "outro": next((item for item in body if item.get("is_outro")), None),
        "clips": clips,
    }
    write_json(out / "timings.json", manifest)
    log.info("Narration ready: %.1fs (%d chapters, %d shorts)", total, len(chapters), len(clips))
    return manifest


def load_timings(out_dir: str | Path) -> dict[str, Any]:
    path = Path(out_dir) / "timings.json"
    if not path.exists():
        raise TTSError(f"No timings found at {path}; run TTS first")
    return json.loads(path.read_text(encoding="utf-8"))


def synthesize_shorts(
    variant: dict[str, Any],
    out_dir: str | Path,
    cfg: dict[str, Any],
    *,
    offline: bool = False,
    only_index: int | None = None,
) -> dict[str, Any]:
    """Synthesise the short clips (long-form narration is not needed).

    With `only_index`, just that clip is narrated; the others stay in the list as
    unsynthesised placeholders so clip numbering is unchanged.
    """
    out = Path(out_dir)
    audio_dir = out / "audio"
    ensure_dirs(audio_dir)
    voice = cfg["audio"].get("narrator_voice", "en-US-AriaNeural")
    rate = str(cfg["audio"].get("rate", "+0%"))
    clips: list[dict[str, Any]] = []
    for idx, clip in enumerate(variant.get("short_clips", []), 1):
        text = f"{clip.get('hook', '')} {clip.get('narration', '')}".strip()
        if not text:
            raise TTSError(f"Short clip {idx} is empty")
        if only_index is not None and idx != only_index:
            clips.append({"index": idx, "hook": clip.get("hook", ""), "synthesised": False})
            continue
        mp3 = audio_dir / f"short_{idx:02d}.mp3"
        duration, words = synthesize_chunk(text, voice, mp3, offline=offline, rate=rate)
        clips.append(
            {
                "index": idx,
                "hook": clip.get("hook", ""),
                "narration": clip.get("narration", ""),
                "caption_style": clip.get("caption_style", "bold_center"),
                "audio": str(mp3),
                "duration": round(duration, 3),
                "words": [w.as_dict() for w in words],
            }
        )
        log.info("Short clip %d narrated: %.1fs", idx, duration)

    manifest_path = out / "timings.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    manifest.update({"voice": voice, "offline": offline, "clips": clips})
    manifest.setdefault("chapters", [])
    manifest.setdefault("total_duration", max((c.get("duration", 0.0) for c in clips), default=0.0))
    write_json(manifest_path, manifest)
    return manifest
