#!/usr/bin/env python3
"""Starprint orchestrator.

Examples
--------
  python main.py --dry-run --type long --variant 1
  python main.py --dry-run --type short --short-index 1
  python main.py --draft --offline
  python main.py --publish
  python main.py --authenticate

The only human decision point is the GitHub Issue approval. Without it,
`--publish` produces and uploads nothing.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from utils import (  # noqa: E402
    ApprovalError,
    ConfigError,
    StarprintError,
    load_config,
    load_dotenv,
    load_json,
    parse_date,
    setup_logging,
    slugify,
    today_utc,
    utcnow,
    write_json,
    is_publish_day,
)

log = logging.getLogger("starprint.main")


def _load_state(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import yaml

    plan_path = ROOT / "content" / "plan.yaml"
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8")) or {}
    history = load_json(ROOT / "content" / "history.json", [])
    return plan, history


def _drafted_ids(cfg: dict[str, Any]) -> set[str]:
    episodes_dir = ROOT / cfg["paths"].get("episodes_dir", "content/episodes")
    if not episodes_dir.exists():
        return set()
    return {path.stem for path in episodes_dir.glob("*.json")}


def _pick_plan_item(plan: dict[str, Any], history: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    from research import choose_plan_item

    return choose_plan_item(plan, history, skip_ids=_drafted_ids(cfg))


def _prepare_episode(cfg: dict[str, Any], args: argparse.Namespace, day: date) -> dict[str, Any]:
    from research import generate_episode, load_episode

    if args.episode:
        candidate = Path(args.episode)
        if candidate.exists():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            log.info("Loaded episode from %s", candidate)
            return data
        data = load_episode(args.episode, cfg)
        if not data:
            raise StarprintError(f"Episode not found: {args.episode}")
        return data

    plan, history = _load_state(cfg)
    plan_item = _pick_plan_item(plan, history, cfg)
    episode = generate_episode(
        plan_item,
        history,
        cfg,
        day.isoformat(),
        offline=bool(args.offline),
    )
    episode["topic"] = plan_item.get("topic", "")
    episode["plan_id"] = plan_item.get("id", "")
    episode["planned_date"] = day.isoformat()
    return episode


def _get_variant(episode: dict[str, Any], number: int) -> dict[str, Any]:
    for variant in episode.get("variants", []):
        if int(variant.get("variant", 0)) == number:
            return variant
    raise StarprintError(f"Variant {number} not found (available: 1-3)")


def _episode_out_dir(episode: dict[str, Any], cfg: dict[str, Any]) -> Path:
    return ROOT / cfg["paths"].get("output_dir", "output") / episode["episode_id"]


def _write_episode_copy(
    episode: dict[str, Any], cfg: dict[str, Any], out: Path, *, persist: bool = True
) -> Path:
    from research import save_episode

    write_json(out / "episode.json", episode)
    if not persist:
        return out / "episode.json"
    return save_episode(episode, cfg)


def _append_history(entry: dict[str, Any], cfg: dict[str, Any], *, dry_run: bool) -> None:
    path = ROOT / "content" / "history.json"
    history = load_json(path, [])
    key = (entry.get("episode_id"), entry.get("type"), entry.get("short_clip_index"))
    history = [
        item for item in history
        if (item.get("episode_id"), item.get("type"), item.get("short_clip_index")) != key
    ]
    history.append(entry)
    if dry_run:
        write_json(ROOT / cfg["paths"].get("output_dir", "output") / "history_entry.json", entry)
        log.info("[dry-run] History entry not written to content/history.json")
        return
    write_json(path, history)


def _with_visual_credits(variant: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the variant with required stock attribution appended."""
    credits = manifest.get("credits") or []
    lines: list[str] = []
    seen: set[str] = set()
    for item in credits:
        text = str(item.get("credit") or "").strip()
        if not text:
            continue
        url = str(item.get("source_url") or "").strip()
        line = f"- {text}" + (f" ({url})" if url else "")
        if line in seen:
            continue
        seen.add(line)
        lines.append(line)
    if not lines:
        return variant
    updated = dict(variant)
    updated["description"] = (
        str(variant.get("description", "")).rstrip()
        + "\n\nVisual credits:\n"
        + "\n".join(lines[:15])
    )
    return updated


SHORTS_SUFFIX = " #Shorts"


def _hashtags(variant: dict[str, Any], limit: int = 2) -> str:
    """`#Shorts` plus up to `limit` hashtags built from the variant's own tags."""
    found: list[str] = []
    for tag in variant.get("tags") or []:
        word = "".join(
            part if part.isupper() else part.capitalize()
            for part in re.split(r"[^0-9A-Za-z]+", str(tag)) if part
        )
        if word and word.lower() != "shorts" and f"#{word}" not in found:
            found.append(f"#{word}")
        if len(found) == limit:
            break
    return " ".join(["#Shorts", *found])


def _short_title(hook: str) -> str:
    """YouTube titles max out at 100 characters; never cut the #Shorts suffix."""
    return hook[: 100 - len(SHORTS_SUFFIX)].rstrip() + SHORTS_SUFFIX


def _short_description(
    variant: dict[str, Any], long_url: str | None, cfg: dict[str, Any], manifest: dict[str, Any] | None = None
) -> str:
    disclaimer = (
        "For entertainment and educational purposes only. "
        "Not psychological, medical, or financial advice."
    )
    parts = []
    if long_url:
        parts.append(f"Full breakdown: {long_url}")
    else:
        parts.append("Full breakdown on the channel.")
    sources = variant.get("sources") or []
    if sources:
        lines = []
        for source in sources[:4]:
            title = str(source.get("title", "")).strip()
            author = str(source.get("author", "")).strip()
            year = str(source.get("year", "")).strip()
            if title:
                lines.append(f"- {author} ({year}). {title}.")
        if lines:
            parts.append("Sources:\n" + "\n".join(lines))
    if manifest:
        credits = manifest.get("credits") or []
        unique = []
        for item in credits:
            text = str(item.get("credit") or "").strip()
            if text and text not in unique:
                unique.append(text)
        if unique:
            parts.append("Visual credits:\n" + "\n".join(f"- {text}" for text in unique[:8]))
    parts.append(disclaimer)
    parts.append(_hashtags(variant))
    return "\n\n".join(parts)


def produce_long(
    episode: dict[str, Any],
    variant: dict[str, Any],
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    issue_number: int | None = None,
) -> dict[str, Any]:
    from build_video import build_long_form
    from captions import flatten_word_dicts, write_srt
    from thumbnail import make_thumbnail
    from tts import synthesize_episode
    from visuals import fetch_visuals
    import upload

    out = _episode_out_dir(episode, cfg)
    out.mkdir(parents=True, exist_ok=True)
    _write_episode_copy(episode, cfg, out, persist=not args.dry_run)
    write_json(out / "variant.json", variant)

    timings = synthesize_episode(episode, variant, out, cfg, offline=args.offline)
    all_words = flatten_word_dicts(timings["chapters"] + ([timings["outro"]] if timings.get("outro") else []))
    srt = write_srt(all_words, out / "captions.srt")

    visual_dir = out / "visuals_long"
    manifest = fetch_visuals(variant, visual_dir, cfg, video_type="long", offline=args.offline)
    thumb = make_thumbnail(variant, out / "thumbnail.jpg", cfg, visual_manifest=manifest)
    video = build_long_form(episode, variant, out, cfg, offline=args.offline, visual_dir=visual_dir)
    upload_variant = _with_visual_credits(variant, manifest)

    result: dict[str, Any] = {
        "episode_id": episode["episode_id"],
        "type": "long_form",
        "variant": variant["variant"],
        "video": str(video),
        "thumbnail": str(thumb),
        "captions": str(srt),
        "duration_seconds": timings["total_duration"],
        "dry_run": bool(args.dry_run),
        "upload": None,
    }

    if args.no_upload:
        log.info("--no-upload set; skipping YouTube upload")
        result["upload"] = {"skipped": True, "reason": "--no-upload"}
        return result

    if args.dry_run:
        dry = upload.upload_video(video, upload_variant, cfg, dry_run=True)
        upload.set_thumbnail("DRY_RUN", thumb, cfg, dry_run=True)
        upload.upload_captions("DRY_RUN", srt, cfg, dry_run=True)
        result["upload"] = dry
        return result

    uploaded = upload.upload_video(video, upload_variant, cfg)
    # The video exists now. A thumbnail or caption failure must not leave the
    # issue pending and history empty, or the next run would upload a duplicate.
    try:
        upload.set_thumbnail(uploaded["id"], thumb, cfg)
    except Exception as exc:  # noqa: BLE001
        log.warning("Video uploaded but thumbnail failed: %s", exc)
    try:
        upload.upload_captions(uploaded["id"], srt, cfg)
    except Exception as exc:  # noqa: BLE001
        log.warning("Video uploaded but captions failed: %s", exc)
    result["upload"] = uploaded
    _append_history(
        {
            "episode_id": episode["episode_id"],
            "type": "long_form",
            "title": variant["title"],
            "thesis": episode.get("thesis", ""),
            "topic": episode.get("topic", ""),
            "variant": variant["variant"],
            "video_id": uploaded["id"],
            "url": uploaded["url"],
            "published_at": utcnow().isoformat(),
            "date": episode.get("planned_date") or today_utc().isoformat(),
        },
        cfg,
        dry_run=False,
    )
    if issue_number:
        from approve import post_publish_update

        post_publish_update(issue_number, uploaded["url"], int(variant["variant"]))
    return result


def _approved_variant_number(history: list[dict[str, Any]], episode_id: str) -> int:
    approved = next(
        (item for item in history if item.get("episode_id") == episode_id
         and item.get("type") == "long_form"),
        None,
    )
    return int(approved.get("variant", 1)) if approved else 1


def _find_short_source(cfg: dict[str, Any], history: list[dict[str, Any]]) -> tuple[dict[str, Any], set[int], str | None]:
    from research import load_episode

    longs = [item for item in history if item.get("type") == "long_form"]
    if not longs:
        raise StarprintError(
            "No long-form episode has been published yet. Publish the long-form first; "
            "Shorts are cut from it."
        )
    latest = sorted(longs, key=lambda item: item.get("published_at", ""))[-1]
    episode = load_episode(latest["episode_id"], cfg)
    if not episode:
        raise StarprintError(
            f"Episode file for {latest['episode_id']} is missing from content/episodes/. "
            "Cannot derive a Short without the approved script."
        )
    used = {
        int(item["short_clip_index"])
        for item in history
        if item.get("type") == "short" and item.get("episode_id") == latest["episode_id"]
        and item.get("short_clip_index") is not None
    }
    return episode, used, latest.get("url")


def produce_short(
    episode: dict[str, Any],
    variant: dict[str, Any],
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    long_url: str | None = None,
) -> dict[str, Any]:
    from build_video import build_short
    from captions import write_ass
    from tts import synthesize_shorts
    from visuals import fetch_visuals
    import upload

    out = _episode_out_dir(episode, cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "variant.json", variant)
    index = int(args.short_index)
    timings = synthesize_shorts(variant, out, cfg, offline=args.offline, only_index=index)
    clips = timings.get("clips", [])
    if not (1 <= index <= len(clips)):
        raise StarprintError(f"Short index {index} not available (clips: {len(clips)})")
    clip = clips[index - 1]
    short_cfg = cfg["video"]["short"]
    ass = write_ass(
        clip["words"], out / f"captions_short_{index:02d}.ass",
        width=int(short_cfg["width"]), height=int(short_cfg["height"]),
        style=clip.get("caption_style", "bold_center"),
    )
    visual_dir = out / "visuals_short"
    manifest = fetch_visuals(variant, visual_dir, cfg, video_type="short", offline=args.offline)
    video = build_short(
        episode, variant, index, out, cfg, offline=args.offline,
        ass_path=ass, visual_dir=visual_dir,
    )

    short_variant = {
        "title": _short_title(str(clip.get("hook", variant["title"]))),
        "description": _short_description(variant, long_url, cfg, manifest),
        "tags": (variant.get("tags", []) + ["Shorts"])[:30],
    }
    result: dict[str, Any] = {
        "episode_id": episode["episode_id"],
        "type": "short",
        "short_clip_index": index,
        "video": str(video),
        "captions": str(ass),
        "duration_seconds": clip["duration"],
        "dry_run": bool(args.dry_run),
        "upload": None,
    }
    if args.no_upload:
        result["upload"] = {"skipped": True, "reason": "--no-upload"}
        return result
    if args.dry_run:
        result["upload"] = upload.upload_video(video, short_variant, cfg, dry_run=True)
        return result

    uploaded = upload.upload_video(video, short_variant, cfg)
    result["upload"] = uploaded
    _append_history(
        {
            "episode_id": episode["episode_id"],
            "type": "short",
            "short_clip_index": index,
            "title": short_variant["title"],
            "thesis": episode.get("thesis", ""),
            "topic": episode.get("topic", ""),
            "video_id": uploaded["id"],
            "url": uploaded["url"],
            "published_at": utcnow().isoformat(),
            "date": episode.get("planned_date") or today_utc().isoformat(),
        },
        cfg,
        dry_run=False,
    )
    return result


def _expire_unanswered(cfg: dict[str, Any]) -> bool:
    """Close unanswered approval issues and release their topics.

    Returns True when an approved draft is still waiting for its publish run.
    """
    from approve import expire_stale_issues

    expired, waiting = expire_stale_issues()
    episodes_dir = ROOT / cfg["paths"].get("episodes_dir", "content/episodes")
    for episode_id in expired:
        path = episodes_dir / f"{episode_id}.json"
        if path.exists():
            path.unlink()
            log.info("Released topic of expired draft %s", episode_id)
    return bool(waiting)


def _draft_flow(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    from approve import create_draft_issue

    day = parse_date(args.date)
    if not args.dry_run and not args.offline and not is_publish_day(cfg, day, "long"):
        log.info("No long-form episode scheduled for %s (%s). Nothing to draft.", day, day.strftime("%A"))
        return 0
    if not args.dry_run and not args.offline and _expire_unanswered(cfg):
        log.warning("An approved draft is still waiting to be published; not drafting another.")
        return 0
    episode = _prepare_episode(cfg, args, day)
    out = _episode_out_dir(episode, cfg)
    out.mkdir(parents=True, exist_ok=True)
    _write_episode_copy(episode, cfg, out, persist=False)
    issue = create_draft_issue(episode, cfg, dry_run=bool(args.dry_run))
    if not args.dry_run:
        # Saved only after the issue exists, so a failed draft never leaves a stuck topic.
        from research import save_episode

        save_episode(episode, cfg)
    write_json(out / "draft.json", {"episode_id": episode["episode_id"], "issue": issue})
    log.info("Draft complete for %s (issue #%s)", episode["episode_id"], issue.get("number"))
    return 0


def _publish_flow(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    day = parse_date(args.date)
    video_type = args.type
    if video_type is None:
        if is_publish_day(cfg, day, "long"):
            video_type = "long"
        elif is_publish_day(cfg, day, "short"):
            video_type = "short"
        else:
            log.info("No publish scheduled for %s (%s). Skipping.", day, day.strftime("%A"))
            return 0

    if args.dry_run:
        episode = _prepare_episode(cfg, args, day)
        variant = _get_variant(episode, args.variant)
        result = (
            produce_long(episode, variant, cfg, args)
            if video_type == "long"
            else produce_short(episode, variant, cfg, args)
        )
        write_json(_episode_out_dir(episode, cfg) / "result.json", result)
        log.info("[dry-run] publish flow complete; nothing was uploaded")
        return 0

    from approve import ApprovalError, get_approval, remind_missing_approval
    from research import load_episode

    _, history = _load_state(cfg)

    if video_type == "short":
        episode, used, long_url = _find_short_source(cfg, history)
        # Use the variant that was approved for the long-form; history records it.
        variant = _get_variant(episode, _approved_variant_number(history, episode["episode_id"]))
        available = [
            int(clip["index"]) for clip in variant.get("short_clips", [])
            if int(clip["index"]) not in used
        ]
        if not available:
            raise StarprintError(
                f"All Shorts for {episode['episode_id']} are already published. "
                "Publish a new long-form episode first."
            )
        index = args.short_index if args.short_index in available else available[0]
        args.short_index = index
        result = produce_short(episode, variant, cfg, args, long_url=long_url)
        write_json(_episode_out_dir(episode, cfg) / "result.json", result)
        log.info("Short published: %s", result["upload"]["url"])
        return 0

    try:
        issue, approval, client = get_approval()
    except ApprovalError as exc:
        log.error("PUBLISH SKIPPED: %s", exc)
        # Best effort: remind on the pending issue, if one exists.
        try:
            from approve import find_pending_issue

            pending, pending_client = find_pending_issue()
            if pending:
                remind_missing_approval(pending, pending_client)
        except Exception as remind_exc:  # noqa: BLE001
            log.warning("Could not post reminder: %s", remind_exc)
        return 2

    episode_id = None
    from approve import extract_episode_id

    episode_id = extract_episode_id(issue)
    if not episode_id:
        log.error("Issue #%s has no episode marker; cannot match a script.", issue["number"])
        return 2
    episode = load_episode(episode_id, cfg)
    if not episode:
        log.error(
            "Episode file %s.json is missing from content/episodes/. Re-run the draft job.",
            episode_id,
        )
        return 2
    variant = _get_variant(episode, approval.variant)
    result = produce_long(episode, variant, cfg, args, issue_number=int(issue["number"]))
    write_json(_episode_out_dir(episode, cfg) / "result.json", result)
    log.info("Episode published: %s", result["upload"]["url"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Starprint YouTube automation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--draft", action="store_true", help="generate 3 variants and open the approval issue")
    mode.add_argument("--publish", action="store_true", help="publish the approved episode (or a Short)")
    mode.add_argument("--authenticate", action="store_true", help="run the one-time YouTube OAuth flow")
    parser.add_argument("--dry-run", action="store_true", help="no uploads, no GitHub writes")
    parser.add_argument("--offline", action="store_true", help="use sample script, silent TTS, synthetic visuals")
    parser.add_argument("--type", choices=["long", "short"], help="force long-form or Short")
    parser.add_argument("--variant", type=int, choices=[1, 2, 3], default=1, help="which variant to produce")
    parser.add_argument("--short-index", type=int, default=1, help="which short_clip to produce")
    parser.add_argument("--date", help="YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--episode", help="episode id or path to an episode JSON")
    parser.add_argument("--no-upload", action="store_true", help="produce locally, skip YouTube")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")
    log.info("Starprint starting (mode=%s, dry_run=%s, offline=%s)", _mode(args), args.dry_run, args.offline)

    try:
        cfg = load_config()
        if args.authenticate:
            import upload

            upload.authenticate(cfg)
            return 0
        if args.draft:
            return _draft_flow(cfg, args)
        if args.publish:
            return _publish_flow(cfg, args)
        # Default local production.
        day = parse_date(args.date)
        video_type = args.type or "long"
        episode = _prepare_episode(cfg, args, day)
        variant = _get_variant(episode, args.variant)
        result = (
            produce_long(episode, variant, cfg, args)
            if video_type == "long"
            else produce_short(episode, variant, cfg, args)
        )
        write_json(_episode_out_dir(episode, cfg) / "result.json", result)
        log.info("Done. Artifacts in %s", _episode_out_dir(episode, cfg))
        return 0
    except ConfigError as exc:
        log.error("Configuration error: %s", exc)
        return 2
    except StarprintError as exc:
        log.error("FAILED: %s", exc)
        return 2
    except KeyboardInterrupt:
        log.warning("Interrupted")
        return 130
    except Exception:  # noqa: BLE001
        log.exception("Unexpected failure")
        return 1


def _mode(args: argparse.Namespace) -> str:
    if args.authenticate:
        return "authenticate"
    if args.draft:
        return "draft"
    if args.publish:
        return "publish"
    return "produce"


if __name__ == "__main__":
    raise SystemExit(main())
