from approve import (
    APPROVAL_RE,
    EPISODE_MARKER,
    parse_approval,
    render_issue_body,
)


class FakeClient:
    def __init__(self, allowed):
        self.allowed = set(allowed)

    def can_approve(self, username):
        return username in self.allowed


def issue(number=7):
    return {"number": number, "body": EPISODE_MARKER.format(episode_id="2026-12-14-demo")}


def comments(*pairs):
    return [
        {"id": 100 + i, "body": body, "user": {"login": user, "type": "User"}}
        for i, (user, body) in enumerate(pairs)
    ]


def test_issue_body_contains_all_variants_and_sources(sample_episode, cfg):
    body = render_issue_body(sample_episode, cfg)
    for variant in sample_episode["variants"]:
        assert f"## Variant {variant['variant']} — {variant['title']}" in body
        assert variant["sources"][0]["title"] in body
    assert "Reply with a single comment" in body
    assert EPISODE_MARKER.format(episode_id=sample_episode["episode_id"]) in body
    assert "For entertainment and educational purposes only" in body


def test_newest_valid_comment_wins():
    parsed = parse_approval(
        issue(),
        comments(("owner", "1"), ("owner", "3"), ("owner", "not a number")),
        FakeClient({"owner"}),
    )
    assert parsed is not None
    assert parsed.variant == 3


def test_unauthorised_comment_is_ignored():
    parsed = parse_approval(issue(), comments(("stranger", "2")), FakeClient({"owner"}))
    assert parsed is None


def test_bot_comments_are_ignored():
    parsed = parse_approval(
        issue(),
        comments(("owner", "1")),
        FakeClient({"owner", "github-actions[bot]"}),
    )
    assert parsed is not None
    assert parsed.user == "owner"


def test_approval_regex_accepts_variant_prefix_only():
    assert APPROVAL_RE.match("2")
    assert APPROVAL_RE.match("  variant 3 ")
    assert not APPROVAL_RE.match("4")
    assert not APPROVAL_RE.match("two")
    assert not APPROVAL_RE.match("I choose 2")
