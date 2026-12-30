from pathlib import Path

from app.config import load_environment


def test_environment_file_is_loaded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OCEL_TEST_ENV_VALUE", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("OCEL_TEST_ENV_VALUE=from-file\n", encoding="utf-8")

    assert load_environment(env_path) is True
    assert __import__("os").environ["OCEL_TEST_ENV_VALUE"] == "from-file"


def test_terminal_environment_takes_precedence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OCEL_TEST_ENV_VALUE", "from-terminal")
    env_path = tmp_path / ".env"
    env_path.write_text("OCEL_TEST_ENV_VALUE=from-file\n", encoding="utf-8")

    load_environment(env_path)

    assert __import__("os").environ["OCEL_TEST_ENV_VALUE"] == "from-terminal"


def test_missing_environment_file_is_allowed(tmp_path: Path) -> None:
    assert load_environment(tmp_path / "missing.env") is False
