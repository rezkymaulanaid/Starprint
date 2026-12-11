"""Shared helpers for the Starprint pipeline.

Kept dependency-light on purpose: config loading, logging, retries, JSON I/O,
env loading, and ffmpeg wrappers live here so every script behaves the same.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

ROOT = Path(__file__).resolve().parent.parent
T = TypeVar("T")

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


class StarprintError(RuntimeError):
    """Base error for expected pipeline failures (clear, actionable)."""


class ConfigError(StarprintError):
    pass


class VisualError(StarprintError):
    pass


class ApprovalError(StarprintError):
    pass


class ResearchError(StarprintError):
    pass


def setup_logging(level: str | int = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    # Keep third-party loggers quiet unless something is wrong.
    for noisy in ("urllib3", "googleapiclient", "google.auth"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def today_utc() -> date:
    return utcnow().date()


def parse_date(value: str | None) -> date:
    if not value:
        return today_utc()
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ConfigError(f"Invalid --date {value!r}; expected YYYY-MM-DD") from exc


def load_dotenv(path: str | Path = ROOT / ".env") -> None:
    """Minimal .env reader. Never overrides already-exported variables."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if value[:1] in ("'", '"') and value.count(value[0]) >= 2:
            value = value[1 : value.index(value[0], 1)]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        if key and key not in os.environ:
            os.environ[key] = value


def env(name: str, default: str | None = None, required: bool = False) -> str | None:
    value = os.getenv(name, default)
    if required and not value:
        raise ConfigError(
            f"Missing environment variable {name}. Add it to .env locally or as a "
            "GitHub Actions secret. See .env.example."
        )
    return value


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.exists():
        raise ConfigError(f"config.yaml not found at {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    for key in ("channel", "schedule", "video", "audio", "visuals", "paths"):
        if key not in data:
            raise ConfigError(f"config.yaml missing required section: {key}")
    return data


def load_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StarprintError(f"Corrupt JSON at {p}: {exc}") from exc


def write_json(path: str | Path, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def write_text(path: str | Path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def slugify(value: str) -> str:
    norm = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    norm = re.sub(r"[^a-zA-Z0-9]+", "-", norm).strip("-").lower()
    return norm or "episode"


def retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 1.5,
    label: str = "operation",
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    logger: logging.Logger | None = None,
) -> T:
    """Exponential backoff (1.5s, 3s, 6s by default). Re-raises last error."""
    log = logger or logging.getLogger("starprint.retry")
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except exceptions as exc:  # noqa: BLE001 - intentional retry catch
            last = exc
            if attempt == attempts:
                break
            delay = base_delay * (2 ** (attempt - 1))
            log.warning(
                "%s failed (attempt %d/%d): %s -- retrying in %.1fs",
                label, attempt, attempts, exc, delay,
            )
            time.sleep(delay)
    raise StarprintError(f"{label} failed after {attempts} attempts: {last}") from last


def run(cmd: Iterable[str], *, timeout: int | None = None, label: str = "ffmpeg") -> subprocess.CompletedProcess:
    args = [str(part) for part in cmd]
    logging.getLogger("starprint.ffmpeg").debug("$ %s", " ".join(args))
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise StarprintError(
            f"{label} binary not found. Install ffmpeg and make sure it is on PATH."
        ) from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-2500:]
        raise StarprintError(f"{label} failed (exit {proc.returncode}):\n{tail}")
    return proc


def ffprobe_duration(path: str | Path) -> float:
    proc = run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        label="ffprobe",
    )
    try:
        return float(proc.stdout.decode().strip())
    except ValueError as exc:
        raise StarprintError(f"Could not read duration of {path}") from exc


def ffprobe_video_size(path: str | Path) -> tuple[int, int]:
    proc = run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0", str(path),
        ],
        label="ffprobe",
    )
    raw = proc.stdout.decode().strip().splitlines()[0]
    width, height = raw.lower().split("x")
    return int(width), int(height)


def ensure_dirs(*paths: str | Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def word_count(text: str) -> int:
    return len(re.findall(r"[\w'’]+", text))


def episode_word_count(variant: dict[str, Any]) -> int:
    parts = [variant.get("hook", ""), variant.get("outro", "")]
    for chapter in variant.get("chapters", []):
        parts.append(chapter.get("narration", ""))
    return word_count(" ".join(parts))


def is_publish_day(cfg: dict[str, Any], day: date, video_type: str) -> bool:
    key = "long_form_days" if video_type == "long" else "shorts_days"
    names = cfg["schedule"].get(key, [])
    weekday = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")[day.weekday()]
    return weekday in [str(n).lower() for n in names]


def secrets_present(*names: str) -> dict[str, bool]:
    return {name: bool(os.getenv(name)) for name in names}
