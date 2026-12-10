from pathlib import Path

import pytest

from creditrag.config import Settings


def test_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Isolate from the developer's environment and any local .env file.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CREDITRAG_DATA_DIR", raising=False)
    monkeypatch.delenv("CREDITRAG_MODEL_DIR", raising=False)

    settings = Settings()

    assert settings.data_dir == Path("data")
    assert settings.model_dir == Path("models")
