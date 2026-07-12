from __future__ import annotations

import os

from te_msi.config.env import load_project_env


def test_load_project_env_does_not_override_existing_values(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "export TEST_ENV_FROM_FILE=loaded\n"
        "TEST_ENV_QUOTED=\"quoted value\"\n"
        "TEST_ENV_EXISTING=from-file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_ENV_EXISTING", "from-shell")

    loaded = load_project_env(env_file)

    assert loaded == env_file
    assert os.environ["TEST_ENV_FROM_FILE"] == "loaded"
    assert os.environ["TEST_ENV_QUOTED"] == "quoted value"
    assert os.environ["TEST_ENV_EXISTING"] == "from-shell"
