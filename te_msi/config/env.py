"""Small dependency-free loader for the project's local ``.env`` file.

The loader intentionally follows the common dotenv rule that an existing
process environment variable wins over a value in ``.env``. This keeps CI,
SLURM, and shell-exported secrets authoritative while making local/server
experiments convenient.
"""

from __future__ import annotations

import os
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _decode_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_project_env(path: str | os.PathLike[str] | None = None, *, override: bool = False) -> Path | None:
    """Load a project ``.env`` file and return its path when it exists.

    ``MSI_ENV_FILE`` can point to an alternate file. Values already present in
    ``os.environ`` are preserved unless ``override=True`` is requested.
    Unsupported dotenv features are ignored deliberately; experiment config
    files only need simple ``KEY=value`` entries.
    """

    env_path = Path(path or os.getenv("MSI_ENV_FILE", _project_root() / ".env"))
    if not env_path.exists():
        return None

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or any(char.isspace() for char in key):
            continue
        if override or key not in os.environ:
            os.environ[key] = _decode_value(value)
    return env_path


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in {None, ""} else default


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in {None, ""} else default


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value in {None, ""}:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}
