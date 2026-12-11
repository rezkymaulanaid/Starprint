import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture()
def root() -> Path:
    return ROOT


@pytest.fixture()
def cfg():
    from utils import load_config

    return load_config(ROOT / "config.yaml")


@pytest.fixture()
def sample_episode():
    import json

    return json.loads((ROOT / "content" / "sample_episode.json").read_text(encoding="utf-8"))
