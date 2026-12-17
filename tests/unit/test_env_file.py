"""A local .env is loaded, the real environment wins, and the file is never committed."""

from __future__ import annotations

import os
from pathlib import Path

from evolv import config

REPO = Path(__file__).parents[2]


def test_a_dotenv_file_populates_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("EVOLV_TEST_ONLY", raising=False)
    path = tmp_path / ".env"
    path.write_text("EVOLV_TEST_ONLY=from-file\n")

    assert config.load_env_file(path) is True
    assert os.environ["EVOLV_TEST_ONLY"] == "from-file"


def test_a_value_already_exported_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLV_TEST_ONLY", "from-shell")
    path = tmp_path / ".env"
    path.write_text("EVOLV_TEST_ONLY=from-file\n")

    config.load_env_file(path)
    assert os.environ["EVOLV_TEST_ONLY"] == "from-shell"


def test_no_file_is_not_an_error(tmp_path):
    assert config.load_env_file(tmp_path / "absent") is False


def test_the_credential_name_the_loader_fills_is_the_one_the_llm_reads(tmp_path, monkeypatch):
    """`graph.llm` reads os.environ[api_key_env]; that is the name the file must set."""
    name = config.Settings().api_key_env
    monkeypatch.delenv(name, raising=False)
    path = tmp_path / ".env"
    path.write_text(f"{name}=not-a-real-key\n")

    config.load_env_file(path)
    assert os.environ[name] == "not-a-real-key"


def test_the_secret_file_is_ignored_and_the_example_is_not():
    rules = (REPO / ".gitignore").read_text().splitlines()
    assert ".env" in rules
    assert "!.env.example" in rules, "the example must stay trackable"


def test_the_example_carries_names_and_no_values():
    text = (REPO / ".env.example").read_text()
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            _, _, value = line.partition("=")
            assert value.strip() == "", f"{line!r} carries a value"
