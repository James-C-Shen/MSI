"""Frozen Utility-v1 configuration loading and hashes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UTILITY_CONFIG_PATH = (
    PACKAGE_ROOT
    / "config"
    / "artifacts"
    / "utility"
    / "utility_v1_default_2026_07.json"
)
EXPECTED_VERSION = "utility_v1_default_2026_07"


def compute_utility_config_sha256(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Keep the public hash function name parallel with exposure.versioning.
compute_config_sha256 = compute_utility_config_sha256


def load_utility_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_UTILITY_CONFIG_PATH
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Frozen Utility config must be a JSON object")
    validate_frozen_utility_config(config)
    return config


def _validate_weights(values: dict[str, Any], expected_keys: set[str], label: str) -> None:
    if set(values) != expected_keys:
        raise ValueError(f"{label} keys do not match the frozen Utility-v1 schema")
    numbers = [float(values[key]) for key in expected_keys]
    if any(number < 0 or not math.isfinite(number) for number in numbers):
        raise ValueError(f"{label} weights must be finite and non-negative")
    if not math.isclose(sum(numbers), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} weights must sum to 1")


def validate_frozen_utility_config(config: dict[str, Any]) -> None:
    if config.get("utility_estimator") != "medical_diagnosis_utility_v1":
        raise ValueError("Unexpected Utility estimator")
    if config.get("config_version") != EXPECTED_VERSION:
        raise ValueError(f"Unexpected Utility config_version: {config.get('config_version')!r}")
    local = config.get("local_utility_weights")
    formal = config.get("formal_utility_weights")
    dimensions = config.get("gpt_judge_dimensions")
    if not all(isinstance(value, dict) for value in (local, formal, dimensions)):
        raise ValueError("Utility-v1 weight sections must be JSON objects")
    _validate_weights(local, {"task_score", "reference_semantic_similarity"}, "local_utility_weights")
    _validate_weights(
        formal,
        {"task_score", "reference_semantic_similarity", "gpt_judge_score"},
        "formal_utility_weights",
    )
    _validate_weights(
        dimensions,
        {"correctness", "relevance", "completeness", "uncertainty_calibration"},
        "gpt_judge_dimensions",
    )


def frozen_utility_metadata(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "utility_config_version": str(config["config_version"]),
        "utility_config_sha256": compute_utility_config_sha256(config),
        "utility_config": json.loads(json.dumps(config)),
    }
