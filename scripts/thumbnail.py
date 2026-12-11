"""Thumbnail generation (1280x720) with Pillow.

One strong headline, one supporting line, brand mark, high contrast. If a stock
photo is available it is used as a darkened background; otherwise the card is a
brand gradient with geometric accents. Text is auto-fitted, never clipped.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from utils import ROOT, run

log = logging.getLogger("starprint.thumbnail")


def _palette() -> dict[str, Any]:
    return json.loads((ROOT / "assets" / "palette.json").read_text(encoding="utf-8"))


def _hex(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    palette = _palette()
    rel = palette.get("font_bold" if bold else "font_body", "assets/fonts/Inter-Bold.ttf")
    path = ROOT / rel
    if not path.exists():
        path = ROOT / "assets" / "fonts" / "Inter-Bold.ttf"
    return ImageFont.truetype(str(path), size)


def _wrap_fit(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    start_size: int,
    *,
    min_size: int = 40,
) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    def wrap(font: ImageFont.FreeTypeFont) -> list[str]:
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            if draw.textlength(candidate, font=font) <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

    size = start_size
    while size >= min_size:
        font = _font(size)
        lines = wrap(font)
        if len(lines) <= 3 and all(draw.textlength(line, font=font) <= max_width for line in lines):
            return font, lines
        size -= 6
    font = _font(min_size)
    return font, wrap(font)[:3]


def _background(visual_manifest: dict[str, Any] | None, size: tuple[int, int]) -> Image.Image:
    width, height = size
    palette = _palette()
    if visual_manifest:
        candidates: list[str] = []
        for chapter in visual_manifest.get("chapters", [])[:3]:
            for photo in chapter.get("photos", []):
                candidates.append(photo["path"])
            for video in chapter.get("videos", []):
                candidates.append(video["path"])
        for path in candidates:
            p = Path(path)
            if not p.exists():
                continue
            if p.suffix.lower() == ".mp4":
                frame = p.with_name(p.stem + "_thumb.jpg")
                try:
                    run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                         "-ss", "1", "-i", str(p), "-frames:v", "1", str(frame)],
                        label="ffmpeg(thumb frame)",
                    )
                    p = frame
                except Exception:  # noqa: BLE001
                    continue
            try:
                img = Image.open(p).convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            # Cover-crop.
            scale = max(width / img.width, height / img.height)
            img = img.resize((int(img.width * scale) + 1, int(img.height * scale) + 1), Image.LANCZOS)
            left = (img.width - width) // 2
            top = (img.height - height) // 2
            img = img.crop((left, top, left + width, top + height))
            img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
            overlay = Image.new("RGB", size, _hex(palette.get("background", "#0B1220")))
            return Image.blend(img, overlay, 0.62)
    # Gradient fallback.
    top = _hex(palette.get("background", "#0B1220"))
    bottom = _hex(palette.get("background_alt", "#111C31"))
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for y in range(height):
        t = y / max(1, height - 1)
        draw.line(
            [(0, y), (width, y)],
            fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)),
        )
    for i, colour_key in enumerate(("accent", "accent_warm", "accent_mint")):
        colour = _hex(palette.get(colour_key, "#5B8CFF"))
        layer = Image.new("RGBA", size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        radius = int(width * (0.22 - 0.03 * i))
        cx, cy = int(width * (0.86 - 0.05 * i)), int(height * (0.30 + 0.18 * i))
        ld.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(*colour, 26))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return img.filter(ImageFilter.GaussianBlur(radius=0.4))


def make_thumbnail(
    variant: dict[str, Any],
    out_path: str | Path,
    cfg: dict[str, Any],
    *,
    visual_manifest: dict[str, Any] | None = None,
) -> Path:
    width = int(cfg.get("thumbnail", {}).get("width", 1280))
    height = int(cfg.get("thumbnail", {}).get("height", 720))
    palette = _palette()
    thumb = variant.get("thumbnail", {})
    headline = str(thumb.get("headline", variant.get("title", "Starprint"))).strip()
    subline = str(thumb.get("subline", "")).strip()

    img = _background(visual_manifest, (width, height)).convert("RGBA")
    draw = ImageDraw.Draw(img)
    accent = _hex(palette.get("accent", "#5B8CFF"))
    warm = _hex(palette.get("accent_warm", "#FFB86B"))
    text_col = _hex(palette.get("text", "#F5F7FB"))
    muted = _hex(palette.get("text_muted", "#9DB0CB"))

    pad = int(width * 0.055)
    # Brand line.
    brand_font = _font(int(height * 0.030))
    draw.text((pad, pad), "STARPRINT", font=brand_font, fill=text_col)
    brand_w = draw.textlength("STARPRINT", font=brand_font)
    draw.rounded_rectangle(
        [pad + brand_w + 16, pad + 8, pad + brand_w + 16 + int(width * 0.055), pad + 16],
        radius=4, fill=warm,
    )

    # Headline.
    font, lines = _wrap_fit(draw, headline, int(width * 0.62), int(height * 0.145))
    y = int(height * 0.30)
    for line in lines:
        draw.text((pad, y), line, font=font, fill=text_col, stroke_width=2, stroke_fill=(8, 12, 20))
        y += int(font.size * 1.08)

    # Accent bar + subline.
    draw.rounded_rectangle(
        [pad, y + 10, pad + int(width * 0.075), y + 18],
        radius=4, fill=accent,
    )
    if subline:
        sub_font, sub_lines = _wrap_fit(
            draw, subline, int(width * 0.62), int(height * 0.058), min_size=26
        )
        sy = y + int(height * 0.055)
        for line in sub_lines[:2]:
            draw.text((pad, sy), line, font=sub_font, fill=warm)
            sy += int(sub_font.size * 1.12)

    # Bottom rule + small promise line (honest, no clickbait).
    rule_y = height - pad
    draw.line([(pad, rule_y), (width - pad, rule_y)], fill=(*muted, 90), width=2)
    small = _font(int(height * 0.024))
    draw.text(
        (pad, rule_y - int(height * 0.045)),
        "personality psychology, held lightly",
        font=small,
        fill=muted,
    )

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dst, quality=93, optimize=True)
    log.info("Thumbnail written: %s", dst)
    return dst
