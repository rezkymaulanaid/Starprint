"""GitHub Issue based human approval gate (no server, no extra cost).

Flow:
- draft job opens one issue labelled `pending-approval` containing all three
  variants, their sources and proposed metadata.
- the channel owner replies with a comment containing exactly `1`, `2` or `3`.
- publish job reads the issue, validates that the approver has write access,
  produces the chosen variant, then comments the URL, closes the issue and adds
  the `published` label.

Approval is intentionally strict: a bare number from an unauthorised account is
ignored, and the newest valid comment wins. Without approval nothing is produced.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from utils import ApprovalError, ROOT, write_json

log = logging.getLogger("starprint.approve")

API = os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/")
DEFAULT_LABEL = "pending-approval"
EXPIRED_LABEL = "expired"
PUBLISHED_LABEL = "published"
EPISODE_MARKER = "<!-- starprint-episode: {episode_id} -->"
APPROVAL_RE = re.compile(r"^\s*(?:variant\s*)?([123])\s*$", re.IGNORECASE)


def _repo() -> str:
    repo = os.getenv("GITHUB_REPOSITORY")
    if not repo:
        raise ApprovalError(
            "GITHUB_REPOSITORY is not set (expected owner/repo). In Actions it is automatic."
        )
    return repo


def _token(required: bool = True) -> str | None:
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if required and not token:
        raise ApprovalError(
            "GITHUB_TOKEN is not set. Locally, export a token with issues:write and contents:write. "
            "In Actions, set `permissions: issues: write, contents: write`."
        )
    return token


@dataclass
class Approval:
    variant: int
    comment_id: int
    user: str
    issue_number: int
    body: str = ""


class GitHubClient:
    def __init__(self, repo: str | None = None, token: str | None = None) -> None:
        self.repo = repo or _repo()
        self.token = token or _token(required=False)
        self.session = requests.Session()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "StarprintBot/1.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self.session.headers.update(headers)

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        url = f"{API}/repos/{self.repo}{path}" if path.startswith("/") else path
        last: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = self.session.request(method, url, timeout=30, **kwargs)
            except requests.RequestException as exc:
                last = exc
            else:
                if response.status_code in (429, 500, 502, 503, 504):
                    last = ApprovalError(f"GitHub API {response.status_code}: {response.text[:300]}")
                elif response.status_code >= 400:
                    # Client errors (404, 403, 422...) will not fix themselves: fail at once.
                    raise ApprovalError(
                        f"GitHub API {method} {path} -> {response.status_code}: {response.text[:500]}"
                    )
                else:
                    return response
            if attempt == 3:
                break
            delay = 2 ** attempt
            log.warning("GitHub API error (%s); retry %d/3 in %ds", last, attempt, delay)
            time.sleep(delay)
        raise ApprovalError(f"GitHub API request failed: {last}")

    def ensure_label(self, name: str, colour: str = "fbca04", description: str = "") -> None:
        response = self.session.get(f"{API}/repos/{self.repo}/labels/{name}", timeout=30)
        if response.status_code == 200:
            return
        if response.status_code != 404:
            raise ApprovalError(f"Could not check label {name}: {response.status_code}")
        self.request(
            "POST", "/labels",
            json={"name": name, "color": colour, "description": description},
        )

    def open_issues(self, label: str = DEFAULT_LABEL) -> list[dict[str, Any]]:
        response = self.request(
            "GET", "/issues",
            params={"state": "open", "labels": label, "per_page": 30, "sort": "created", "direction": "desc"},
        )
        return [item for item in response.json() if "pull_request" not in item]

    def issue(self, number: int) -> dict[str, Any]:
        return self.request("GET", f"/issues/{number}").json()

    def comments(self, number: int) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for page in range(1, 11):
            batch = self.request(
                "GET", f"/issues/{number}/comments", params={"per_page": 100, "page": page}
            ).json()
            found.extend(batch)
            if len(batch) < 100:
                break
        return found

    def create_issue(self, title: str, body: str, labels: list[str]) -> dict[str, Any]:
        for label in labels:
            self.ensure_label(
                label,
                colour="fbca04" if label == DEFAULT_LABEL else "0e8a16",
                description="Starprint human approval gate" if label == DEFAULT_LABEL else "Published episode",
            )
        return self.request(
            "POST", "/issues", json={"title": title, "body": body, "labels": labels},
        ).json()

    def comment(self, number: int, body: str) -> dict[str, Any]:
        return self.request("POST", f"/issues/{number}/comments", json={"body": body}).json()

    def close(self, number: int) -> None:
        self.request("PATCH", f"/issues/{number}", json={"state": "closed"})

    def add_labels(self, number: int, labels: list[str]) -> None:
        for label in labels:
            self.ensure_label(label, colour="0e8a16")
        self.request("POST", f"/issues/{number}/labels", json={"labels": labels})

    def remove_label(self, number: int, label: str) -> None:
        response = self.session.delete(f"{API}/repos/{self.repo}/issues/{number}/labels/{label}", timeout=30)
        if response.status_code not in (200, 204, 404):
            log.warning("Could not remove label %s from #%s: %s", label, number, response.status_code)

    def can_approve(self, username: str) -> bool:
        owner = self.repo.split("/")[0].lower()
        if username.lower() == owner:
            return True
        try:
            response = self.session.get(
                f"{API}/repos/{self.repo}/collaborators/{username}/permission", timeout=30
            )
            if response.status_code != 200:
                return False
            permission = response.json().get("permission", "none")
            return permission in {"admin", "maintain", "write"}
        except requests.RequestException as exc:
            log.warning("Permission check failed for %s: %s", username, exc)
            return False


def render_issue_body(episode: dict[str, Any], cfg: dict[str, Any]) -> str:
    episode_id = episode["episode_id"]
    lines: list[str] = [
        EPISODE_MARKER.format(episode_id=episode_id),
        f"# Episode draft — {episode_id}",
        "",
        f"**Series:** `{episode.get('series', '')}`  ",
        f"**Thesis:** {episode.get('thesis', '')}  ",
        f"**Schedule:** draft 01:00 UTC · publish 10:00 UTC (17:00 WIB)",
        "",
        "Reply with a single comment: **`1`**, **`2`**, or **`3`**.",
        "Only the newest valid comment from the repo owner or a collaborator counts.",
        "If no valid approval exists by publish time, nothing is produced or uploaded.",
        "",
    ]
    for variant in episode.get("variants", []):
        number = variant.get("variant")
        lines += [
            "---",
            "",
            f"## Variant {number} — {variant.get('title', '')}",
            "",
            f"**Angle:** {variant.get('angle', '')}",
            "",
            f"**Hook:** {variant.get('hook', '')}",
            "",
            f"**Proposed thumbnail:** *{variant.get('thumbnail', {}).get('headline', '')}* / "
            f"{variant.get('thumbnail', {}).get('subline', '')}",
            "",
        ]
        chapters = variant.get("chapters", [])
        lines += ["<details>", f"<summary><strong>Full script ({len(chapters)} chapters)</strong></summary>", ""]
        for idx, chapter in enumerate(chapters, 1):
            lines += [f"### {idx}. {chapter.get('heading', '')}", "", chapter.get("narration", ""), ""]
        lines += [f"**Outro:** {variant.get('outro', '')}", "", "</details>", ""]
        lines += ["<details>", "<summary><strong>Sources</strong></summary>", ""]
        for source in variant.get("sources", []):
            lines.append(
                f"- {source.get('author', '')} ({source.get('year', '')}). *{source.get('title', '')}*. "
                f"{source.get('note', '')}"
            )
        lines += ["", "</details>", ""]
        lines += ["<details>", "<summary><strong>Description & tags</strong></summary>", ""]
        lines += [variant.get("description", ""), "", "**Tags:** " + ", ".join(variant.get("tags", [])), "", "</details>", ""]
    lines += [
        "---",
        "",
        "> Compliance: sources are mandatory, framing is tradition/folklore/popular psychology, "
        "and every description carries the required disclaimer. No auto-publish without this approval.",
    ]
    return "\n".join(lines)


def create_draft_issue(
    episode: dict[str, Any],
    cfg: dict[str, Any],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    body = render_issue_body(episode, cfg)
    if dry_run:
        path = ROOT / "output" / episode["episode_id"] / "issue.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        log.info("[dry-run] Issue body written to %s (no GitHub call)", path)
        return {"number": 0, "html_url": "", "dry_run": True}
    try:
        client = GitHubClient()
    except ApprovalError as exc:
        raise ApprovalError(str(exc)) from exc
    title = f"[Draft] {episode['episode_id']} — {episode['variants'][0].get('title', '')}"
    issue = client.create_issue(title, body, [DEFAULT_LABEL])
    log.info("Opened approval issue #%s: %s", issue["number"], issue.get("html_url", ""))
    return issue


def find_pending_issue(episode_id: str | None = None) -> tuple[dict[str, Any] | None, GitHubClient | None]:
    client = GitHubClient()
    issues = client.open_issues(DEFAULT_LABEL)
    if not issues:
        return None, client
    if episode_id:
        marker = EPISODE_MARKER.format(episode_id=episode_id)
        for issue in issues:
            if marker in (issue.get("body") or ""):
                return issue, client
    return issues[0], client


def parse_approval(issue: dict[str, Any], comments: list[dict[str, Any]], client: GitHubClient) -> Approval | None:
    for comment in reversed(comments):
        body = (comment.get("body") or "").strip()
        match = APPROVAL_RE.match(body)
        if not match:
            continue
        user = (comment.get("user") or {}).get("login", "")
        if (comment.get("user") or {}).get("type") == "Bot":
            log.info("Ignoring approval from bot account %s", user)
            continue
        if not client.can_approve(user):
            log.warning("Ignoring approval from %s: no write permission", user)
            continue
        return Approval(
            variant=int(match.group(1)),
            comment_id=int(comment["id"]),
            user=user,
            issue_number=int(issue["number"]),
            body=body,
        )
    return None


def get_approval(episode_id: str | None = None) -> tuple[dict[str, Any], Approval, GitHubClient]:
    issue, client = find_pending_issue(episode_id)
    if issue is None:
        raise ApprovalError(
            "No open issue labelled pending-approval. Nothing to publish. "
            "Run the draft job first, then reply 1/2/3 on the issue."
        )
    assert client is not None
    comments = client.comments(issue["number"])
    approval = parse_approval(issue, comments, client)
    if approval is None:
        raise ApprovalError(
            f"Issue #{issue['number']} has no valid approval comment yet. "
            "Reply 1, 2 or 3 from the repo owner or a collaborator."
        )
    log.info(
        "Approval found on issue #%s: variant %d by %s",
        issue["number"], approval.variant, approval.user,
    )
    return issue, approval, client


def remind_missing_approval(issue: dict[str, Any], client: GitHubClient | None) -> None:
    if client is None:
        try:
            client = GitHubClient()
        except ApprovalError:
            return
    try:
        client.comment(
            int(issue["number"]),
            "Still waiting for approval. Reply with `1`, `2` or `3` to choose a variant. "
            "Nothing will be produced or uploaded until then.",
        )
    except ApprovalError as exc:
        log.warning("Could not post reminder comment: %s", exc)


def post_publish_update(
    issue_number: int,
    url: str,
    variant: int,
    *,
    client: GitHubClient | None = None,
) -> None:
    client = client or GitHubClient()
    try:
        client.comment(
            issue_number,
            f"Variant **{variant}** published: {url}\n\nThe episode has been added to `content/history.json`.",
        )
        client.add_labels(issue_number, [PUBLISHED_LABEL])
        client.remove_label(issue_number, DEFAULT_LABEL)
        client.close(issue_number)
        log.info("Issue #%s updated, labelled published, and closed", issue_number)
    except ApprovalError as exc:
        log.warning("Uploaded, but could not update issue #%s: %s", issue_number, exc)


def expire_stale_issues(client: GitHubClient | None = None) -> tuple[list[str], list[str]]:
    """Close approval issues that nobody answered, so their topics can be drafted again.

    Returns (expired episode ids, ids that are approved but not yet published).
    Approved issues are left open: they are waiting for their publish run.
    """
    client = client or GitHubClient()
    expired: list[str] = []
    waiting: list[str] = []
    for issue in client.open_issues(DEFAULT_LABEL):
        number = int(issue["number"])
        episode_id = extract_episode_id(issue)
        if parse_approval(issue, client.comments(number), client) is not None:
            if episode_id:
                waiting.append(episode_id)
            continue
        try:
            client.comment(
                number,
                "Expired: no approval arrived before the next draft. Nothing was uploaded; "
                "the topic goes back to the queue.",
            )
            client.ensure_label(EXPIRED_LABEL, colour="cccccc", description="Draft nobody approved")
            client.add_labels(number, [EXPIRED_LABEL])
            client.remove_label(number, DEFAULT_LABEL)
            client.close(number)
        except ApprovalError as exc:
            log.warning("Could not expire issue #%s: %s", number, exc)
            continue
        log.info("Expired unanswered issue #%s (%s)", number, episode_id)
        if episode_id:
            expired.append(episode_id)
    return expired, waiting


def extract_episode_id(issue: dict[str, Any]) -> str | None:
    match = re.search(r"<!-- starprint-episode: (\S+) -->", issue.get("body") or "")
    return match.group(1) if match else None


def save_approval_record(approval: Approval, out_path: str | Path) -> None:
    write_json(out_path, approval.__dict__)
