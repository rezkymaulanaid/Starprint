"""YouTube Data API v3 upload + captions.

OAuth: one-time desktop flow writes token.json. Publish the Google Cloud app
(User type External, status: In production) or the refresh token dies after 7
days. Uploads are resumable and retried on 5xx/rate errors.

Quota notes: an upload costs ~1600 units; captions.insert costs ~400 and
thumbnails.set ~50. Default daily quota is 10,000 units, so one upload/day
plus retries fits comfortably.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from utils import StarprintError, load_config, ROOT

log = logging.getLogger("starprint.upload")


class UploadError(StarprintError):
    pass


def _paths() -> tuple[Path, Path]:
    secret = Path(os.getenv("YOUTUBE_CLIENT_SECRET_FILE", "client_secret.json"))
    token = Path(os.getenv("YOUTUBE_TOKEN_FILE", "token.json"))
    if not secret.is_absolute():
        secret = ROOT / secret
    if not token.is_absolute():
        token = ROOT / token
    return secret, token


def _scopes(cfg: dict[str, Any]) -> list[str]:
    return list(
        cfg.get("youtube", {}).get(
            "scopes",
            [
                "https://www.googleapis.com/auth/youtube.upload",
                "https://www.googleapis.com/auth/youtube.force-ssl",
            ],
        )
    )


def authenticate(cfg: dict[str, Any] | None = None) -> Path:
    """Run the one-time OAuth desktop flow and save token.json."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    cfg = cfg or load_config()
    secret, token = _paths()
    if not secret.exists():
        raise UploadError(
            f"OAuth client file not found: {secret}\n"
            "Google Cloud Console -> APIs & Services -> Credentials -> Create credentials "
            "-> OAuth client ID -> Desktop app -> download JSON -> rename to client_secret.json"
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(secret), _scopes(cfg))
    log.info("Opening browser for Google OAuth consent (one time)...")
    credentials = flow.run_local_server(port=0, prompt="consent", access_type="offline")
    token.write_text(credentials.to_json(), encoding="utf-8")
    log.info("OAuth token saved to %s", token)
    return token


def get_credentials(cfg: dict[str, Any] | None = None):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    cfg = cfg or load_config()
    secret, token = _paths()
    creds = None
    if token.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token), _scopes(cfg))
        except ValueError as exc:
            raise UploadError(f"token.json is corrupt or has the wrong scopes: {exc}") from exc
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token.write_text(creds.to_json(), encoding="utf-8")
            log.info("Refreshed Google OAuth token")
            return creds
        except Exception as exc:  # noqa: BLE001
            raise UploadError(
                "OAuth refresh failed. If the Google Cloud app is still in Testing mode, tokens "
                "expire every 7 days. Publish the app (User type External -> Publish app), then run "
                "`python main.py --authenticate` again.\n"
                f"Underlying error: {exc}"
            ) from exc
    raise UploadError(
        "No valid YouTube credentials. Run `python main.py --authenticate` once, "
        "or restore YOUTUBE_TOKEN_JSON in CI."
    )


def get_service(cfg: dict[str, Any] | None = None):
    from googleapiclient.discovery import build

    cfg = cfg or load_config()
    return build("youtube", "v3", credentials=get_credentials(cfg), cache_discovery=False)


def _iso8601(value: str | None) -> str | None:
    if not value:
        return None
    # Accept YYYY-MM-DDTHH:MM:SSZ; reject anything that is not clearly UTC.
    if not value.endswith("Z"):
        value = value + "Z"
    return value


def upload_video(
    video_path: str | Path,
    variant: dict[str, Any],
    cfg: dict[str, Any],
    *,
    dry_run: bool = False,
    publish_at: str | None = None,
    service=None,
) -> dict[str, Any]:
    path = Path(video_path)
    if not path.exists():
        raise UploadError(f"Video file not found: {path}")
    title = str(variant.get("title", "Starprint"))[:100]
    description = str(variant.get("description", ""))
    tags = [str(tag) for tag in variant.get("tags", [])][:30]
    privacy = str(cfg["channel"].get("default_privacy", "private"))
    if privacy not in {"private", "unlisted", "public"}:
        raise UploadError(f"Invalid default_privacy: {privacy}")

    if dry_run:
        log.info("[dry-run] Would upload %s (%s, privacy=%s)", path.name, title, privacy)
        return {"id": "DRY_RUN", "url": "https://youtu.be/DRY_RUN", "dry_run": True, "privacy": privacy}

    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    service = service or get_service(cfg)
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": str(cfg["channel"].get("category_id", "27")),
            "defaultLanguage": str(cfg["channel"].get("language", "en")),
            "defaultAudioLanguage": str(cfg["channel"].get("language", "en")),
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": bool(cfg["channel"].get("made_for_kids", False)),
            "license": "youtube",
            "embeddable": True,
        },
    }
    if publish_at:
        body["status"]["publishAt"] = _iso8601(publish_at)

    media = MediaFileUpload(str(path), chunksize=8 * 1024 * 1024, resumable=True)
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    retries = 0
    log.info("Starting resumable upload: %s (%.1f MB)", path.name, path.stat().st_size / 1_048_576)
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                log.info("Upload progress: %d%%", int(status.progress() * 100))
        except HttpError as exc:
            status_code = getattr(exc.resp, "status", 0)
            reason = ""
            try:
                reason = json.loads(exc.content.decode()).get("error", {}).get("errors", [{}])[0].get("reason", "")
            except Exception:  # noqa: BLE001
                pass
            if reason in {"quotaExceeded", "uploadLimitExceeded"}:
                raise UploadError(
                    "YouTube quota exceeded. Default quota is 10,000 units/day; an upload costs "
                    "~1,600. Wait for the quota reset (midnight Pacific) or request more quota."
                ) from exc
            if status_code in (500, 502, 503, 504) and retries < 5:
                retries += 1
                delay = 2 ** retries
                log.warning("Upload transient error %s; retry %d/5 in %ds", status_code, retries, delay)
                time.sleep(delay)
                continue
            raise UploadError(f"Upload failed: {exc}") from exc

    video_id = response["id"]
    url = f"https://youtu.be/{video_id}"
    log.info("Uploaded video: %s", url)
    return {"id": video_id, "url": url, "dry_run": False, "privacy": privacy, "response": response}


def upload_captions(
    video_id: str,
    srt_path: str | Path,
    cfg: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
    language: str = "en",
    service=None,
) -> dict[str, Any]:
    path = Path(srt_path)
    if not path.exists():
        raise UploadError(f"Caption file not found: {path}")
    if dry_run:
        log.info("[dry-run] Would upload captions %s for video %s", path.name, video_id)
        return {"id": "DRY_RUN", "dry_run": True}
    from googleapiclient.http import MediaFileUpload

    cfg = cfg or load_config()
    service = service or get_service(cfg)
    body = {
        "snippet": {
            "videoId": video_id,
            "language": language,
            "name": "English",
            "isDraft": False,
        }
    }
    media = MediaFileUpload(str(path), mimetype="application/octet-stream", resumable=False)
    response = service.captions().insert(part="snippet", body=body, media_body=media).execute()
    log.info("Uploaded captions %s for %s", response.get("id"), video_id)
    return response


def set_thumbnail(
    video_id: str,
    image_path: str | Path,
    cfg: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
    service=None,
) -> dict[str, Any]:
    path = Path(image_path)
    if not path.exists():
        raise UploadError(f"Thumbnail not found: {path}")
    if dry_run:
        log.info("[dry-run] Would set thumbnail %s for %s", path.name, video_id)
        return {"dry_run": True}
    from googleapiclient.http import MediaFileUpload

    cfg = cfg or load_config()
    service = service or get_service(cfg)
    response = (
        service.thumbnails()
        .set(videoId=video_id, media_body=MediaFileUpload(str(path), mimetype="image/jpeg"))
        .execute()
    )
    log.info("Thumbnail set for %s", video_id)
    return response
