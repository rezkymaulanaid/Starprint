"""Visual sourcing with a strict fallback chain, plus generated graphics.

Chain (only providers with credentials are active):
  1. Pixabay videos   (real motion, cached 24h, downloaded locally)
  2. Pixabay photos
  3. Unsplash photos  (photographer credit required)
  4. Openverse        (license + attribution required, 20/min, 200/day)
  5. Wikimedia Commons (no key, serial requests, descriptive User-Agent)

If a provider returns 403/429/an empty result, the next one is tried and the log
records which provider actually served the asset. If every provider fails, the
pipeline raises VisualError: we never render a video without visuals. The only
exception is explicit `--offline`, which uses clearly-labelled synthetic media
for pipeline tests; it must never be used for publishing.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import logging
import math
import os
import re
import shutil
import textwrap
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from utils import (
    ROOT,
    VisualError,
    ensure_dirs,
    ffprobe_duration,
    ffprobe_video_size,
    retry,
    run,
    slugify,
)

log = logging.getLogger("starprint.visuals")

USER_AGENT = "StarprintBot/1.0 (educational video pipeline; contact: repo owner)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})


@dataclass
class VisualAsset:
    kind: str  # video | photo | card
    path: str
    provider: str
    keywords: str = ""
    credit: str = ""
    source_url: str = ""
    license: str = ""
    width: int = 0
    height: int = 0
    duration: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


class RateLimiter:
    def __init__(self, max_calls: int, period_seconds: float) -> None:
        self.max_calls = max_calls
        self.period = period_seconds
        self.calls: deque[float] = deque()

    def wait(self) -> None:
        now = time.monotonic()
        while self.calls and now - self.calls[0] > self.period:
            self.calls.popleft()
        if len(self.calls) >= self.max_calls:
            sleep_for = self.period - (now - self.calls[0]) + 0.05
            if sleep_for > 0:
                log.info("Rate limit reached; sleeping %.1fs", sleep_for)
                time.sleep(sleep_for)
            self.wait()
            return
        self.calls.append(time.monotonic())


PIXABAY_LIMITER = RateLimiter(95, 60)     # documented limit: 100 req / 60s
OPENVERSE_LIMITER = RateLimiter(19, 60)   # documented limit: 20 / min
OPENVERSE_DAILY = {"window": "", "count": 0}
WIKIMEDIA_LOCK = {"last": 0.0}


def _openverse_daily_ok() -> bool:
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if OPENVERSE_DAILY["window"] != today:
        OPENVERSE_DAILY["window"] = today
        OPENVERSE_DAILY["count"] = 0
    if OPENVERSE_DAILY["count"] >= 200:
        log.warning("Openverse daily limit (200) reached; skipping provider today")
        return False
    OPENVERSE_DAILY["count"] += 1
    return True


def _hash(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _extension(url: str, content_type: str = "") -> str:
    path_ext = Path(url.split("?")[0]).suffix.lower()
    if path_ext in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm", ".mov", ".mkv"}:
        return path_ext
    mapping = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/quicktime": ".mov",
    }
    return mapping.get(content_type.split(";")[0].strip(), ".bin")


def _download(url: str, dst: Path, *, kind: str, max_mb: int = 90) -> Path:
    ensure_dirs(dst.parent)
    tmp = dst.with_suffix(dst.suffix + ".part")

    def _attempt() -> Path:
        with SESSION.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if kind == "photo" and not content_type.startswith("image/"):
                raise VisualError(f"Expected an image, got {content_type} from {url[:120]}")
            if kind == "video" and not (
                content_type.startswith("video/") or content_type == "application/octet-stream"
            ):
                raise VisualError(f"Expected a video, got {content_type} from {url[:120]}")
            written = 0
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=262_144):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_mb * 1024 * 1024:
                        raise VisualError(f"File larger than {max_mb}MB: {url[:120]}")
                    handle.write(chunk)
        if written < 1024:
            raise VisualError(f"Downloaded file too small ({written} bytes): {url[:120]}")
        if kind == "photo":
            with Image.open(tmp) as img:
                img.verify()
        else:
            run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(tmp)],
                label="ffprobe(download)",
            )
        shutil.move(str(tmp), str(dst))
        return dst

    try:
        return retry(_attempt, attempts=3, base_delay=1.5, label=f"download {kind}")
    finally:
        tmp.unlink(missing_ok=True)


def _cached(key: str, ttl_hours: float) -> VisualAsset | None:
    cache_dir = ROOT / "cache" / "visuals" / key
    meta = cache_dir / "meta.json"
    if not meta.exists():
        return None
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        age = time.time() - float(data.get("created", 0))
        if age > ttl_hours * 3600:
            shutil.rmtree(cache_dir, ignore_errors=True)
            return None
        asset = VisualAsset(**data["asset"])
        if not Path(asset.path).exists():
            return None
        return asset
    except (json.JSONDecodeError, KeyError, TypeError):
        shutil.rmtree(cache_dir, ignore_errors=True)
        return None


def _store_cache(key: str, asset: VisualAsset) -> None:
    cache_dir = ROOT / "cache" / "visuals" / key
    ensure_dirs(cache_dir)
    (cache_dir / "meta.json").write_text(
        json.dumps({"created": time.time(), "asset": asset.as_dict()}, indent=2),
        encoding="utf-8",
    )


def _best_pixabay_video(videos: dict[str, Any]) -> dict[str, Any] | None:
    for quality in ("medium", "large", "small", "tiny"):
        item = videos.get(quality)
        if item and item.get("url"):
            return item
    return None


def _strip_html(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value or "")).strip()


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------


def search_pixabay_videos(keywords: list[str], orientation: str, cfg: dict[str, Any]) -> list[VisualAsset]:
    key = os.getenv("PIXABAY_API_KEY")
    if not key:
        log.info("Pixabay video: skipped (no PIXABAY_API_KEY)")
        return []
    results: list[VisualAsset] = []
    for query in keywords:
        PIXABAY_LIMITER.wait()
        try:
            response = SESSION.get(
                "https://pixabay.com/api/videos/",
                params={
                    "key": key, "q": query, "orientation": orientation,
                    "safesearch": "true", "per_page": int(cfg["visuals"].get("pixabay_per_page", 12)),
                },
                timeout=int(cfg["visuals"].get("request_timeout_seconds", 30)),
            )
        except requests.RequestException as exc:
            log.warning("Pixabay video request failed for %r: %s", query, exc)
            continue
        if response.status_code in (403, 429):
            log.warning("Pixabay video rate limited/blocked (%s) for %r", response.status_code, query)
            continue
        if response.status_code != 200:
            log.warning("Pixabay video HTTP %s for %r", response.status_code, query)
            continue
        hits = response.json().get("hits", [])
        for hit in hits:
            rendition = _best_pixabay_video(hit.get("videos", {}))
            if not rendition:
                continue
            results.append(
                VisualAsset(
                    kind="video",
                    path="",
                    provider="pixabay_video",
                    keywords=query,
                    credit=f"Video by {hit.get('user', 'Pixabay contributor')} on Pixabay",
                    source_url=hit.get("pageURL", ""),
                    license="Pixabay Content License",
                    width=int(rendition.get("width", 0)),
                    height=int(rendition.get("height", 0)),
                    meta={"download_url": rendition["url"], "id": hit.get("id")},
                )
            )
        if results:
            break
    log.info("Pixabay video: %d candidate(s)", len(results))
    return results


def search_pixabay_photos(keywords: list[str], orientation: str, cfg: dict[str, Any]) -> list[VisualAsset]:
    key = os.getenv("PIXABAY_API_KEY")
    if not key:
        log.info("Pixabay photo: skipped (no PIXABAY_API_KEY)")
        return []
    results: list[VisualAsset] = []
    for query in keywords:
        PIXABAY_LIMITER.wait()
        try:
            response = SESSION.get(
                "https://pixabay.com/api/",
                params={
                    "key": key, "q": query, "image_type": "photo",
                    "orientation": orientation, "safesearch": "true",
                    "per_page": int(cfg["visuals"].get("pixabay_per_page", 12)),
                },
                timeout=int(cfg["visuals"].get("request_timeout_seconds", 30)),
            )
        except requests.RequestException as exc:
            log.warning("Pixabay photo request failed for %r: %s", query, exc)
            continue
        if response.status_code in (403, 429):
            log.warning("Pixabay photo rate limited/blocked (%s) for %r", response.status_code, query)
            continue
        if response.status_code != 200:
            log.warning("Pixabay photo HTTP %s for %r", response.status_code, query)
            continue
        for hit in response.json().get("hits", []):
            url = hit.get("largeImageURL") or hit.get("webformatURL")
            if not url:
                continue
            results.append(
                VisualAsset(
                    kind="photo",
                    path="",
                    provider="pixabay_photo",
                    keywords=query,
                    credit=f"Photo by {hit.get('user', 'Pixabay contributor')} on Pixabay",
                    source_url=hit.get("pageURL", ""),
                    license="Pixabay Content License",
                    width=int(hit.get("imageWidth", 0)),
                    height=int(hit.get("imageHeight", 0)),
                    meta={"download_url": url, "id": hit.get("id")},
                )
            )
        if results:
            break
    log.info("Pixabay photo: %d candidate(s)", len(results))
    return results


def search_unsplash(keywords: list[str], orientation: str, cfg: dict[str, Any]) -> list[VisualAsset]:
    key = os.getenv("UNSPLASH_ACCESS_KEY")
    if not key:
        log.info("Unsplash: skipped (no UNSPLASH_ACCESS_KEY)")
        return []
    results: list[VisualAsset] = []
    headers = {"Authorization": f"Client-ID {key}"}
    for query in keywords:
        try:
            response = SESSION.get(
                "https://api.unsplash.com/search/photos",
                params={
                    "query": query,
                    "orientation": "portrait" if orientation == "vertical" else "landscape",
                    "per_page": 8,
                    "content_filter": "high",
                },
                headers=headers,
                timeout=int(cfg["visuals"].get("request_timeout_seconds", 30)),
            )
        except requests.RequestException as exc:
            log.warning("Unsplash request failed for %r: %s", query, exc)
            continue
        if response.status_code in (401, 403, 429):
            log.warning("Unsplash unavailable (%s); trying next provider", response.status_code)
            break
        if response.status_code != 200:
            log.warning("Unsplash HTTP %s for %r", response.status_code, query)
            continue
        for item in response.json().get("results", []):
            urls = item.get("urls", {})
            url = urls.get("regular") or urls.get("full")
            if not url:
                continue
            photographer = item.get("user", {}).get("name", "Unknown photographer")
            results.append(
                VisualAsset(
                    kind="photo",
                    path="",
                    provider="unsplash",
                    keywords=query,
                    credit=f"Photo by {photographer} on Unsplash",
                    source_url=item.get("links", {}).get("html", ""),
                    license="Unsplash License (attribution required by Starprint policy)",
                    width=int(item.get("width", 0)),
                    height=int(item.get("height", 0)),
                    meta={"download_url": url, "id": item.get("id")},
                )
            )
        if results:
            break
    log.info("Unsplash: %d candidate(s)", len(results))
    return results


def search_openverse(keywords: list[str], orientation: str, cfg: dict[str, Any]) -> list[VisualAsset]:
    if not _openverse_daily_ok():
        return []
    results: list[VisualAsset] = []
    for query in keywords:
        OPENVERSE_LIMITER.wait()
        try:
            response = SESSION.get(
                "https://api.openverse.org/v1/images/",
                params={
                    "q": query,
                    "page_size": 8,
                    "aspect_ratio": "tall" if orientation == "vertical" else "wide",
                    "mature": "false",
                },
                timeout=int(cfg["visuals"].get("request_timeout_seconds", 30)),
            )
        except requests.RequestException as exc:
            log.warning("Openverse request failed for %r: %s", query, exc)
            continue
        if response.status_code == 429:
            log.warning("Openverse rate limited (429); trying next provider")
            break
        if response.status_code != 200:
            log.warning("Openverse HTTP %s for %r", response.status_code, query)
            continue
        for item in response.json().get("results", []):
            url = item.get("url")
            if not url:
                continue
            license_name = f"CC {str(item.get('license', '')).upper()} {item.get('license_version', '')}".strip()
            creator = item.get("creator") or "Unknown creator"
            title = item.get("title") or "Untitled"
            results.append(
                VisualAsset(
                    kind="photo",
                    path="",
                    provider="openverse",
                    keywords=query,
                    credit=f'"{title}" by {creator}, {license_name}, via Openverse',
                    source_url=item.get("foreign_landing_url") or item.get("detail_url", ""),
                    license=license_name,
                    width=int(item.get("width") or 0),
                    height=int(item.get("height") or 0),
                    meta={"download_url": url, "id": item.get("id")},
                )
            )
        if results:
            break
    log.info("Openverse: %d candidate(s)", len(results))
    return results


def search_wikimedia(keywords: list[str], orientation: str, cfg: dict[str, Any]) -> list[VisualAsset]:
    results: list[VisualAsset] = []
    for query in keywords:
        # Wikimedia asks clients to be polite; serialise and space requests.
        wait = 0.6 - (time.monotonic() - WIKIMEDIA_LOCK["last"])
        if wait > 0:
            time.sleep(wait)
        WIKIMEDIA_LOCK["last"] = time.monotonic()
        try:
            response = SESSION.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query", "format": "json", "generator": "search",
                    "gsrnamespace": 6, "gsrsearch": f"filetype:bitmap {query}",
                    "gsrlimit": 8, "prop": "imageinfo",
                    "iiprop": "url|size|extmetadata", "iiurlwidth": 1920,
                    "origin": "*",
                },
                timeout=int(cfg["visuals"].get("request_timeout_seconds", 30)),
            )
        except requests.RequestException as exc:
            log.warning("Wikimedia request failed for %r: %s", query, exc)
            continue
        if response.status_code == 429:
            log.warning("Wikimedia rate limited (429); trying next provider")
            break
        if response.status_code != 200:
            log.warning("Wikimedia HTTP %s for %r", response.status_code, query)
            continue
        pages = response.json().get("query", {}).get("pages", {})
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            url = info.get("thumburl") or info.get("url")
            if not url or not re.search(r"\.(jpe?g|png|webp)$", url.split("?")[0], re.I):
                continue
            extmeta = info.get("extmetadata", {})
            artist = _strip_html(extmeta.get("Artist", {}).get("value", "")) or "Wikimedia contributor"
            license_name = _strip_html(extmeta.get("LicenseShortName", {}).get("value", "")) or "See Commons page"
            results.append(
                VisualAsset(
                    kind="photo",
                    path="",
                    provider="wikimedia",
                    keywords=query,
                    credit=f"{page.get('title', 'Image')} by {artist}, {license_name}, via Wikimedia Commons",
                    source_url=info.get("descriptionurl", ""),
                    license=license_name,
                    width=int(info.get("width") or 0),
                    height=int(info.get("height") or 0),
                    meta={"download_url": url, "id": page.get("pageid")},
                )
            )
        if results:
            break
    log.info("Wikimedia: %d candidate(s)", len(results))
    return results


PROVIDERS: dict[str, Callable[[list[str], str, dict[str, Any]], list[VisualAsset]]] = {
    "pixabay_video": search_pixabay_videos,
    "pixabay_photo": search_pixabay_photos,
    "unsplash": search_unsplash,
    "openverse": search_openverse,
    "wikimedia": search_wikimedia,
}


# --------------------------------------------------------------------------
# Offline fixture (pipeline testing only)
# --------------------------------------------------------------------------


def _offline_video(query: str, size: tuple[int, int], dst: Path) -> VisualAsset:
    width, height = size
    # Half resolution keeps the synthetic fixture cheap to generate; the clip
    # builder upscales it to the target size, which is fine for a smoke test.
    width, height = max(2, width // 2), max(2, height // 2)
    digest = int(hashlib.sha1(query.encode()).hexdigest(), 16)
    c0 = 0x0B1220 + (digest % 0x0A0A0A)
    c1 = 0x1D4ED8 + (digest % 0x303030)
    ensure_dirs(dst.parent)
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i",
            f"gradients=s={width}x{height}:d=9:speed=0.04:c0=0x{c0:06x}:c1=0x{c1:06x}",
            "-vf", "format=yuv420p",
            "-t", "9", "-r", "30", "-c:v", "libx264", "-preset", "ultrafast",
            "-crf", "20",
            str(dst),
        ],
        label="ffmpeg(offline video)",
    )
    return VisualAsset(
        kind="video", path=str(dst), provider="offline_fixture", keywords=query,
        credit="Synthetic offline fixture (not for publishing)",
        license="Generated locally", width=width, height=height, duration=9.0,
    )


def _offline_photo(query: str, size: tuple[int, int], dst: Path) -> VisualAsset:
    width, height = size
    digest = int(hashlib.sha1(query.encode()).hexdigest(), 16)
    base = Image.new("RGB", (width, height), (11, 18, 32))
    draw = ImageDraw.Draw(base)
    for y in range(height):
        t = y / max(1, height - 1)
        colour = (
            int(11 + t * 40),
            int(18 + t * 30),
            int(32 + t * 90),
        )
        draw.line([(0, y), (width, y)], fill=colour)
    for i in range(5):
        radius = int((width * (0.10 + 0.05 * i)) + (digest >> (i * 3)) % 50)
        cx = int(width * (0.2 + 0.15 * i))
        cy = int(height * (0.3 + 0.1 * (i % 3)))
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(91, 140, 255, 40),
        )
        base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    base = base.filter(ImageFilter.GaussianBlur(radius=max(2, width // 400)))
    ensure_dirs(dst.parent)
    base.save(dst, quality=92)
    return VisualAsset(
        kind="photo", path=str(dst), provider="offline_fixture", keywords=query,
        credit="Synthetic offline fixture (not for publishing)",
        license="Generated locally", width=width, height=height,
    )


# --------------------------------------------------------------------------
# Asset resolution
# --------------------------------------------------------------------------


def resolve_asset(
    keywords: list[str],
    *,
    kind: str,
    orientation: str,
    size: tuple[int, int],
    out_dir: Path,
    cfg: dict[str, Any],
    offline: bool = False,
    used: set[str] | None = None,
) -> VisualAsset | None:
    used = used or set()
    ttl = float(cfg["visuals"].get("cache_hours", 24))
    queries = keywords or ["abstract calm background"]

    if offline:
        for query in queries:
            key = _hash("offline", kind, query, orientation, str(size))
            cached = _cached(key, ttl)
            if cached and cached.path not in used:
                return cached
            dst = ROOT / "cache" / "visuals" / key / f"offline{'.mp4' if kind == 'video' else '.jpg'}"
            asset = _offline_video(query, size, dst) if kind == "video" else _offline_photo(query, size, dst)
            _store_cache(key, asset)
            return asset
        return None

    order = [p for p in cfg["visuals"].get("providers", list(PROVIDERS)) if p in PROVIDERS]
    # Video can only come from a video provider. Photos use the photo chain.
    # A photo provider is never mistaken for a video source.
    if kind == "video":
        order = [p for p in order if p == "pixabay_video"]
    else:
        order = [p for p in order if p != "pixabay_video"]
    for query in queries:
        for provider in order:
            fn = PROVIDERS.get(provider)
            if not fn:
                continue
            key = _hash(provider, kind, query, orientation, str(size))
            cached = _cached(key, ttl)
            if cached and cached.path not in used:
                log.info("Visual cache hit: %s (%s, %r)", provider, kind, query)
                return cached
            try:
                candidates = fn([query], orientation, cfg)
            except Exception as exc:  # noqa: BLE001 - chain must continue
                log.warning("%s failed for %r: %s -- trying next provider", provider, query, exc)
                continue
            for candidate in candidates:
                if candidate.path in used:
                    continue
                url = candidate.meta.get("download_url")
                if not url:
                    continue
                ext = _extension(url)
                dst = ROOT / "cache" / "visuals" / key / f"asset{ext}"
                try:
                    _download(url, dst, kind=candidate.kind)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Download failed from %s: %s", provider, exc)
                    continue
                candidate.path = str(dst)
                candidate.duration = ffprobe_duration(dst) if candidate.kind == "video" else 0.0
                if candidate.kind == "video":
                    candidate.width, candidate.height = ffprobe_video_size(dst)
                _store_cache(key, candidate)
                log.info(
                    "Visual served by %s (%s, %r, %dx%d)",
                    provider, candidate.kind, query, candidate.width, candidate.height,
                )
                return candidate
            log.info("%s returned no usable %s for %r; next provider", provider, kind, query)
    return None


# --------------------------------------------------------------------------
# Generated graphics
# --------------------------------------------------------------------------


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    palette = json.loads((ROOT / "assets" / "palette.json").read_text(encoding="utf-8"))
    rel = palette.get("font_bold" if bold else "font_body", "assets/fonts/Inter-Bold.ttf")
    path = ROOT / rel
    if not path.exists():
        path = ROOT / "assets" / "fonts" / "Inter-Bold.ttf"
    return ImageFont.truetype(str(path), size=size)


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Path,
    max_width: int,
    max_height: int,
    start: int,
    min_size: int = 28,
) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    size = start
    while size >= min_size:
        font = ImageFont.truetype(str(font_path), size=size)
        # Wrap by measured width, not characters.
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if draw.textlength(candidate, font=font) <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        line_height = int(size * 1.18)
        if len(lines) * line_height <= max_height:
            return font, lines
        size -= 4
    font = ImageFont.truetype(str(font_path), size=max(min_size, 24))
    return font, textwrap.wrap(text, width=22)


def _gradient(size: tuple[int, int], top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for y in range(height):
        t = y / max(1, height - 1)
        draw.line(
            [(0, y), (width, y)],
            fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)),
        )
    return img


def _hex(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def make_card(
    text: str,
    out_path: str | Path,
    *,
    size: tuple[int, int],
    palette: dict[str, Any],
    kind: str = "chapter",
    label: str = "",
    brand: str = "STARPRINT",
) -> Path:
    """Render a full-frame typographic card (used for chapters, quotes, diagrams)."""
    width, height = size
    bg = _hex(palette.get("background", "#0B1220"))
    alt = _hex(palette.get("background_alt", "#111C31"))
    accent = _hex(palette.get("accent", "#5B8CFF"))
    warm = _hex(palette.get("accent_warm", "#FFB86B"))
    mint = _hex(palette.get("accent_mint", "#6EE7C0"))
    text_col = _hex(palette.get("text", "#F5F7FB"))
    muted = _hex(palette.get("text_muted", "#9DB0CB"))

    img = _gradient(size, bg, alt).convert("RGBA")
    draw = ImageDraw.Draw(img)
    pad = int(width * 0.085)
    font_path = ROOT / palette.get("font_bold", "assets/fonts/Inter-Bold.ttf")
    body_path = ROOT / palette.get("font_body", "assets/fonts/Inter-Regular.ttf")

    if kind == "diagram":
        labels = [part.strip() for part in re.split(r"[|;]", text) if part.strip()][:4]
        cols, rows = 2, 2
        gap = int(width * 0.02)
        box_w = (width - pad * 2 - gap) // cols
        box_h = (height - pad * 2 - gap) // rows
        colours = [accent, warm, mint, _hex(palette.get("danger", "#FF7A90"))]
        for idx in range(4):
            x = pad + (idx % cols) * (box_w + gap)
            y = pad + (idx // cols) * (box_h + gap)
            draw.rounded_rectangle([x, y, x + box_w, y + box_h], radius=28, fill=(22, 35, 59, 255))
            draw.rounded_rectangle([x, y, x + box_w, y + 14], radius=7, fill=colours[idx % len(colours)])
            label_text = labels[idx] if idx < len(labels) else ""
            font, lines = _fit_text(draw, label_text, font_path, box_w - 60, box_h - 120, int(box_w * 0.12))
            text_y = y + box_h // 2 - (len(lines) * int(font.size * 1.18)) // 2
            for line in lines:
                w = draw.textlength(line, font=font)
                draw.text((x + (box_w - w) / 2, text_y), line, font=font, fill=text_col)
                text_y += int(font.size * 1.18)
    else:
        if kind == "quote":
            quote_font = _font(int(width * 0.16), bold=True)
            draw.text((pad - 10, pad - int(height * 0.09)), '"', font=quote_font, fill=accent)
        if kind == "number":
            number = re.search(r"\d+", text)
            big = number.group(0) if number else text[:2]
            big_font = _font(int(height * 0.32), bold=True)
            draw.text((pad, int(height * 0.18)), big, font=big_font, fill=accent)
            text = text.replace(big, "", 1).strip(" -:.") or text

        if label:
            label_font = _font(int(height * 0.026), bold=True)
            draw.text((pad, pad), label.upper(), font=label_font, fill=muted)
        start_size = int(height * 0.10) if kind != "quote" else int(height * 0.075)
        max_text_h = int(height * 0.55) if kind != "quote" else int(height * 0.50)
        font, lines = _fit_text(draw, text or " ", font_path, width - pad * 2, max_text_h, start_size)
        y = int(height * 0.36) - (len(lines) * int(font.size * 1.18)) // 2
        if kind == "number":
            y = int(height * 0.52)
        for line in lines:
            draw.text((pad, y), line, font=font, fill=text_col)
            y += int(font.size * 1.18)
        draw.rounded_rectangle(
            [pad, y + 18, pad + int(width * 0.16), y + 26],
            radius=4, fill=accent,
        )

    brand_font = _font(int(height * 0.022), bold=True)
    draw.text((pad, height - pad - brand_font.size), brand, font=brand_font, fill=muted, spacing=4)
    if body_path.exists():
        hint_font = _font(int(height * 0.018), bold=False)
        hint = "psychology, held lightly"
        w = draw.textlength(hint, font=hint_font)
        draw.text((width - pad - w, height - pad - hint_font.size), hint, font=hint_font, fill=muted)

    dst = Path(out_path)
    ensure_dirs(dst.parent)
    img.convert("RGB").save(dst, quality=94)
    return dst


def ken_burns_clip(
    image: str | Path,
    out_path: str | Path,
    *,
    duration: float,
    size: tuple[int, int],
    fps: int = 30,
    zoom_in: bool = True,
) -> Path:
    width, height = size
    frames = max(2, int(round(duration * fps)))
    # Spread the 14% zoom over the whole clip so motion never stalls mid-shot.
    step = 0.139 / frames
    if zoom_in:
        zoom = f"min(zoom+{step:.6f},1.14)"
    else:
        zoom = f"if(lte(zoom,1.0),1.14,max(1.001,zoom-{step:.6f}))"
    vf = (
        f"scale={int(width * 1.3)}:-2:force_original_aspect_ratio=increase,"
        f"crop={int(width * 1.3)}:{int(height * 1.3)},"
        f"zoompan=z='{zoom}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":s={width}x{height}:fps={fps},format=yuv420p"
    )
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-i", str(image),
            "-vf", vf, "-t", f"{duration:.3f}", "-r", str(fps),
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            str(out_path),
        ],
        label="ffmpeg(ken burns)",
    )
    return Path(out_path)


def stock_video_clip(
    video: str | Path,
    out_path: str | Path,
    *,
    duration: float,
    size: tuple[int, int],
    fps: int = 30,
    start: float = 0.0,
) -> Path:
    width, height = size
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=yuv420p"
    )
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-stream_loop", "-1", "-ss", f"{start:.3f}", "-i", str(video),
            "-vf", vf, "-t", f"{duration:.3f}", "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            str(out_path),
        ],
        label="ffmpeg(stock clip)",
    )
    return Path(out_path)


def card_clip(
    card_image: str | Path,
    out_path: str | Path,
    *,
    duration: float,
    size: tuple[int, int],
    fps: int = 30,
    slide_seconds: float = 0.45,
) -> Path:
    width, height = size
    fade_out_start = max(0.0, duration - 0.35)
    # Slide the opaque card in from the right over a brand-coloured base.
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x0B1220:s={width}x{height}:d={duration:.3f}:r={fps}",
            "-loop", "1", "-i", str(card_image),
            "-filter_complex",
            f"[1:v]format=rgba,fade=t=in:st=0:d=0.28,fade=t=out:st={fade_out_start:.3f}:d=0.35[ov];"
            f"[0:v][ov]overlay=x='W-W*min(t/{slide_seconds},1)':y=0:shortest=1,format=yuv420p",
            "-t", f"{duration:.3f}", "-r", str(fps), "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            str(out_path),
        ],
        label="ffmpeg(card clip)",
    )
    return Path(out_path)


# --------------------------------------------------------------------------
# Episode-level fetch
# --------------------------------------------------------------------------


def fetch_visuals(
    variant: dict[str, Any],
    out_dir: str | Path,
    cfg: dict[str, Any],
    *,
    video_type: str = "long",
    offline: bool = False,
) -> dict[str, Any]:
    out = Path(out_dir)
    visual_dir = out
    ensure_dirs(visual_dir)
    size = (
        (cfg["video"]["short"]["width"], cfg["video"]["short"]["height"])
        if video_type == "short"
        else (cfg["video"]["long_form"]["width"], cfg["video"]["long_form"]["height"])
    )
    orientation = (
        cfg["visuals"].get("orientation_short", "vertical")
        if video_type == "short"
        else cfg["visuals"].get("orientation_long", "horizontal")
    )
    palette = json.loads((ROOT / "assets" / "palette.json").read_text(encoding="utf-8"))
    chapters = variant.get("chapters", [])
    used: set[str] = set()
    chapter_assets: list[dict[str, Any]] = []
    credits: list[dict[str, Any]] = []
    stock_count = 0
    failures: list[str] = []

    for idx, chapter in enumerate(chapters, 1):
        videos: list[VisualAsset] = []
        photos: list[VisualAsset] = []
        video_keywords = [str(k) for k in chapter.get("pixabay_video_keywords", [])][:3]
        photo_keywords = [str(k) for k in chapter.get("pixabay_photo_keywords", [])][:3]

        for query_set in (video_keywords, photo_keywords):
            asset = resolve_asset(
                query_set, kind="video", orientation=orientation, size=size,
                out_dir=visual_dir, cfg=cfg, offline=offline, used=used,
            )
            if asset:
                used.add(asset.path)
                videos.append(asset)
                if asset.provider != "offline_fixture":
                    stock_count += 1
                break

        for query_set in (photo_keywords, video_keywords):
            asset = resolve_asset(
                query_set, kind="photo", orientation=orientation, size=size,
                out_dir=visual_dir, cfg=cfg, offline=offline, used=used,
            )
            if asset:
                used.add(asset.path)
                photos.append(asset)
                if asset.provider != "offline_fixture":
                    stock_count += 1

        card_kind = "chapter"
        brief = str(chapter.get("visual_brief", "")).lower()
        if "diagram" in brief or "|" in str(chapter.get("card_text", "")):
            card_kind = "diagram"
        elif "number" in brief or re.search(r"\b\d{1,2}\b", str(chapter.get("card_text", ""))):
            card_kind = "number"
        elif "quote" in brief:
            card_kind = "quote"
        card_path = make_card(
            str(chapter.get("card_text", chapter.get("heading", ""))),
            visual_dir / f"card_{idx:02d}.jpg",
            size=size, palette=palette, kind=card_kind, label=f"Chapter {idx:02d}",
        )
        card = VisualAsset(
            kind="card", path=str(card_path), provider="pillow",
            credit="Starprint original graphic", license="Own work",
            width=size[0], height=size[1], keywords="typographic card",
        )

        chapter_assets.append(
            {
                "index": idx,
                "heading": chapter.get("heading", ""),
                "videos": [v.as_dict() for v in videos],
                "photos": [p.as_dict() for p in photos],
                "card": card.as_dict(),
            }
        )
        for asset in videos + photos:
            if asset.provider != "offline_fixture":
                credits.append(
                    {
                        "provider": asset.provider,
                        "kind": asset.kind,
                        "keywords": asset.keywords,
                        "credit": asset.credit,
                        "license": asset.license,
                        "source_url": asset.source_url,
                    }
                )
        if not videos and not photos:
            failures.append(f"chapter {idx}: no stock video or photo found")

    if not offline and stock_count == 0:
        raise VisualError(
            "No stock visuals could be fetched from any provider. "
            "Check PIXABAY_API_KEY / UNSPLASH_ACCESS_KEY, network access, and provider quotas. "
            "Refusing to render a video without visuals. Details: " + "; ".join(failures[:6])
        )
    if failures:
        log.warning("Some chapters used generated cards only: %s", "; ".join(failures))

    manifest = {
        "video_type": video_type,
        "orientation": orientation,
        "size": {"width": size[0], "height": size[1]},
        "chapters": chapter_assets,
        "credits": credits,
        "stock_assets": stock_count,
    }
    from utils import write_json

    write_json(visual_dir / "manifest.json", manifest)
    write_json(visual_dir / "credits.json", credits)
    log.info("Visuals ready: %d stock asset(s), %d chapter(s)", stock_count, len(chapter_assets))
    return manifest


def build_chapter_visual_clips(
    chapter_visual: dict[str, Any],
    *,
    duration: float,
    size: tuple[int, int],
    cfg: dict[str, Any],
    out_dir: Path,
    prefix: str,
    video_share: float,
) -> list[dict[str, Any]]:
    """Create moving clips covering `duration` seconds for one chapter.

    Target share of real video comes from config (60% long-form, 80% shorts).
    Cards open each chapter. No single static shot runs longer than
    `max_static_seconds`; photos use Ken Burns and cards animate, so motion is
    continuous even without stock footage.
    """
    fps = int(cfg["video"].get("fps", 30))
    xf = float(cfg["video"].get("crossfade_seconds", 0.3))
    max_static = float(cfg["video"].get("max_static_seconds", 8))
    segment = min(float(cfg["video"].get("segment_seconds", 7)), max_static)
    videos = [VisualAsset(**v) for v in chapter_visual.get("videos", [])]
    photos = [VisualAsset(**p) for p in chapter_visual.get("photos", [])]
    card = VisualAsset(**chapter_visual["card"])

    clips: list[dict[str, Any]] = []
    remaining = duration
    open_card = min(4.0, max(2.0, duration * 0.18))
    if remaining > open_card + 1:
        # The card is a still JPEG: it must be rendered to a real clip first.
        open_path = out_dir / f"{prefix}_open_card.mp4"
        card_clip(card.path, open_path, duration=open_card + xf, size=size, fps=fps)
        clips.append(
            {
                "type": "card", "path": str(open_path), "duration": round(open_card, 3),
                "provider": card.provider, "kind": "card",
            }
        )
        remaining -= open_card

    # Build a repeating pattern that approximates the requested video share.
    pattern: list[str] = []
    if videos and photos:
        video_weight = max(1, round(video_share / max(0.01, 1 - video_share)))
        pattern = ["video"] * video_weight + ["photo"]
    elif videos:
        pattern = ["video"]
    elif photos:
        pattern = ["photo"]
    else:
        pattern = ["card"]

    cursor = 0
    video_idx = 0
    photo_idx = 0
    card_idx = 0
    while remaining > 0.4:
        # Split what is left into equal parts so the chapter never ends with a
        # 0.5s orphan clip (or a card stretched past the static limit).
        parts_left = max(1, math.ceil(remaining / segment))
        length = remaining / parts_left
        choice = pattern[cursor % len(pattern)]
        cursor += 1
        out_path = out_dir / f"{prefix}_seg_{len(clips):03d}.mp4"

        if choice == "video" and videos:
            asset = videos[video_idx % len(videos)]
            video_idx += 1
            stock_video_clip(
                asset.path, out_path, duration=length + xf, size=size, fps=fps,
                start=0.8 if asset.duration > length + 1 else 0.0,
            )
            clips.append(
                {"type": "video", "path": str(out_path), "duration": round(length, 3),
                 "provider": asset.provider, "kind": asset.kind}
            )
        elif choice == "photo" and photos:
            asset = photos[photo_idx % len(photos)]
            photo_idx += 1
            ken_burns_clip(asset.path, out_path, duration=length + xf, size=size, fps=fps,
                           zoom_in=(photo_idx % 2 == 0))
            clips.append(
                {"type": "photo", "path": str(out_path), "duration": round(length, 3),
                 "provider": asset.provider, "kind": asset.kind}
            )
        else:
            # Generated graphic: alternate between the chapter card and a quote card.
            if card_idx == 0:
                source = card.path
            else:
                source = str(out_dir / f"{prefix}_extra_card_{card_idx}.jpg")
                make_card(
                    chapter_visual.get("heading", " "),
                    source,
                    size=size,
                    palette=json.loads((ROOT / "assets" / "palette.json").read_text(encoding="utf-8")),
                    kind="quote",
                    label="Key idea",
                )
            card_idx += 1
            card_clip(source, out_path, duration=length + xf, size=size, fps=fps)
            clips.append(
                {"type": "card", "path": str(out_path), "duration": round(length, 3),
                 "provider": "pillow", "kind": "card"}
            )
        remaining -= length

    if not clips:
        # Very short chapter: one animated card is still a visual, never a black frame.
        out_path = out_dir / f"{prefix}_seg_000.mp4"
        card_clip(card.path, out_path, duration=max(1.0, duration) + xf, size=size, fps=fps)
        clips.append(
            {"type": "card", "path": str(out_path), "duration": round(max(1.0, duration), 3),
             "provider": "pillow", "kind": "card"}
        )
    return clips


def cleanup_visual_cache(max_age_days: int = 7) -> None:
    root = ROOT / "cache" / "visuals"
    if not root.exists():
        return
    cutoff = time.time() - max_age_days * 86400
    for entry in root.iterdir():
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue
