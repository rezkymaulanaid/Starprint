import pytest

import approve
from approve import ApprovalError, GitHubClient


class _Resp:
    def __init__(self, status, payload=None):
        self.status_code, self._payload, self.text = status, payload if payload is not None else [], "body"

    def json(self):
        return self._payload


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def request(self, method, url, timeout=None, **kwargs):
        self.calls.append((method, url, kwargs.get("params")))
        return self.responses.pop(0)


def _client(monkeypatch, responses):
    monkeypatch.setattr(approve.time, "sleep", lambda s: None)
    client = GitHubClient(repo="owner/repo", token="t")
    client.session = _Session(responses)
    return client


def test_client_errors_are_not_retried(monkeypatch):
    client = _client(monkeypatch, [_Resp(404)])
    with pytest.raises(ApprovalError, match="404"):
        client.request("GET", "/issues/1")
    assert len(client.session.calls) == 1


def test_server_errors_are_retried(monkeypatch):
    client = _client(monkeypatch, [_Resp(503), _Resp(200, {"ok": 1})])
    assert client.request("GET", "/issues/1").json() == {"ok": 1}
    assert len(client.session.calls) == 2


def test_persistent_server_errors_give_up_after_three_tries(monkeypatch):
    client = _client(monkeypatch, [_Resp(502), _Resp(502), _Resp(502)])
    with pytest.raises(ApprovalError, match="request failed"):
        client.request("GET", "/issues/1")
    assert len(client.session.calls) == 3


def test_comments_are_paginated(monkeypatch):
    page1 = [{"id": i} for i in range(100)]
    page2 = [{"id": 100 + i} for i in range(5)]
    client = _client(monkeypatch, [_Resp(200, page1), _Resp(200, page2)])
    assert len(client.comments(7)) == 105
    assert [call[2]["page"] for call in client.session.calls] == [1, 2]


class _FakeClient:
    def __init__(self, issues):
        self.issues, self.closed, self.labels = issues, [], []

    def open_issues(self, label):
        return self.issues

    def comments(self, number):
        return []

    def comment(self, number, body):
        pass

    def ensure_label(self, *a, **k):
        pass

    def add_labels(self, number, labels):
        self.labels.append((number, labels))

    def remove_label(self, number, label):
        pass

    def close(self, number):
        self.closed.append(number)


def _issue(number, episode_id):
    return {"number": number, "body": f"<!-- starprint-episode: {episode_id} -->"}


def test_expire_closes_unanswered_but_keeps_approved(monkeypatch):
    client = _FakeClient([_issue(1, "2026-12-07-a"), _issue(2, "2026-12-14-b")])
    monkeypatch.setattr(
        approve, "parse_approval",
        lambda issue, comments, client: object() if issue["number"] == 2 else None,
    )
    expired, waiting = approve.expire_stale_issues(client)
    assert expired == ["2026-12-07-a"]
    assert waiting == ["2026-12-14-b"]
    assert client.closed == [1]
    assert client.labels == [(1, [approve.EXPIRED_LABEL])]
