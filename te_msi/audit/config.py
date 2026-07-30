"""Frozen Audit-TIE v0 configuration and reproducibility metadata."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_CONFIG_PATH = (
    PACKAGE_ROOT
    / "config"
    / "artifacts"
    / "audit"
    / "audit_tie_v0_default_2026_07.json"
)
EXPECTED_VERSION = "audit_tie_v0_no_indirect_2026_07"


def compute_audit_config_sha256(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_audit_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_AUDIT_CONFIG_PATH
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_audit_config(config)
    return config


def _require_weights(section: dict[str, Any], expected: dict[str, float], name: str) -> None:
    if set(section) != set(expected):
        raise ValueError(f"{name} keys do not match frozen Audit-TIE v0 config")
    for key, value in expected.items():
        if not math.isclose(float(section[key]), value, abs_tol=1e-12):
            raise ValueError(f"{name}.{key} changed from frozen Audit-TIE v0 value")


def validate_audit_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict) or config.get("estimator") != "audit_tie_v0":
        raise ValueError("Invalid Audit-TIE estimator")
    if config.get("config_version") != EXPECTED_VERSION:
        raise ValueError(f"Unexpected Audit-TIE config version: {config.get('config_version')!r}")
    aggregation = config.get("aggregation")
    attacker = config.get("attacker")
    fallback = config.get("fallback")
    if not isinstance(aggregation, dict) or not isinstance(attacker, dict) or not isinstance(fallback, dict):
        raise ValueError("Audit-TIE config requires aggregation, attacker, and fallback sections")
    _require_weights(
        aggregation,
        {
            **{
                "alpha_visibility": 0.4117647058823529,
                "alpha_recoverability": 0.29411764705882354,
                "alpha_semantic": 0.29411764705882354,
                "alpha_inference": 0.0,
            },
            "lambda_sensitive": 0.50,
            "lambda_avoidable": 0.25,
            "lambda_joint": 0.20,
            "lambda_metadata": 0.05,
            "kappa": 2.0,
        },
        "aggregation",
    )
    if attacker.get("candidate_score") != "mean_token_logprob":
        raise ValueError("Audit-TIE v0 requires mean_token_logprob candidate scoring")
    if float(attacker.get("candidate_temperature", 0.0)) <= 0:
        raise ValueError("candidate_temperature must be positive")
    for key in ("max_candidates", "batch_size", "max_prompt_length", "max_candidate_tokens"):
        if int(attacker.get(key, 0)) <= 0:
            raise ValueError(f"attacker.{key} must be positive")
    if fallback.get("mode") not in {"strict", "hybrid"}:
        raise ValueError("Audit-TIE fallback mode must be strict or hybrid")
    coverage = float(fallback.get("minimum_attack_coverage", -1))
    if not 0 <= coverage <= 1:
        raise ValueError("minimum_attack_coverage must be in [0, 1]")


def audit_config_metadata(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "audit_tie_config_version": str(config["config_version"]),
        "audit_tie_config_sha256": compute_audit_config_sha256(config),
        "audit_tie_config": json.loads(json.dumps(config)),
    }
