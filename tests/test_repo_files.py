from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_workflows_are_valid_yaml():
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict), path


def test_mit_license_is_present_and_named():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "Copyright (c) 2026 rezkymaulanaid" in text
    assert "Permission is hereby granted, free of charge" in text


def test_font_license_is_untouched():
    assert "SIL Open Font License" in (ROOT / "assets" / "fonts" / "LICENSE.txt").read_text(encoding="utf-8")


def test_community_files_exist():
    for name in ("CONTRIBUTING.md", "SECURITY.md"):
        assert (ROOT / name).read_text(encoding="utf-8").strip(), name


def test_llm_settings_are_consistent_across_config_env_and_workflows():
    import llm

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["research"]["provider"] in llm.PRESETS
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    draft = (ROOT / ".github" / "workflows" / "draft.yml").read_text(encoding="utf-8")
    for name in ("LLM_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        assert name in draft
    assert "LLM_API_KEY" in env_example
    # Publishing never calls the LLM, so it must not receive the key.
    publish = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    assert "LLM_API_KEY" not in publish and "GROQ_API_KEY" not in publish
