from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_env_example_contains_no_api_key_material() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"\bsk-[A-Za-z0-9_-]{16,}\b", text)
    assert "OPENAI_API_KEY=" in text


def test_install_cmd_is_an_executable_batch_script_not_html() -> None:
    text = (ROOT / "install.cmd").read_text(encoding="utf-8")
    assert text.lstrip().lower().startswith("@echo off")
    assert "<!doctype html" not in text.lower()
    assert "pip install -e" in text


def test_unified_dependency_and_offline_test_entries_exist() -> None:
    assert (ROOT / "pyproject.toml").is_file()
    assert (ROOT / "scripts" / "install.sh").is_file()
    assert (ROOT / "scripts" / "test_offline.sh").is_file()
    assert (ROOT / "scripts" / "test_offline.cmd").is_file()
