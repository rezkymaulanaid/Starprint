from main import _short_description, _with_visual_credits


def test_visual_credits_appended_once():
    variant = {"description": "Body."}
    manifest = {
        "credits": [
            {"credit": "Photo by Ada on Unsplash", "source_url": "https://unsplash.test/a"},
            {"credit": "Photo by Ada on Unsplash", "source_url": "https://unsplash.test/a"},
            {"credit": "", "source_url": "https://ignored.test"},
        ]
    }
    updated = _with_visual_credits(variant, manifest)
    assert updated["description"].startswith("Body.")
    assert updated["description"].count("Photo by Ada") == 1
    assert "https://unsplash.test/a" in updated["description"]
    assert variant["description"] == "Body."


def test_visual_credits_noop_without_credits():
    variant = {"description": "Body."}
    assert _with_visual_credits(variant, {"credits": []}) is variant


def test_short_description_has_sources_disclaimer_and_credits():
    variant = {
        "sources": [{"title": "A Study", "author": "Ada", "year": 2020}],
        "description": "Full text",
    }
    text = _short_description(
        variant, None, {}, {"credits": [{"credit": "Photo by Ada"}]}
    )
    assert "Full breakdown on the channel." in text
    assert "Ada (2020). A Study." in text
    assert "Photo by Ada" in text
    assert "Not psychological, medical, or financial advice." in text
