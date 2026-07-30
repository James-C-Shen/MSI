"""Frozen Fast-TIE configuration loading and reproducibility hashes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from te_msi.exposure.config import FastTIEConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FAST_TIE_CONFIG_PATH = (
    PACKAGE_ROOT
    / "config"
    / "artifacts"
    / "fast_tie"
    / "fast_tie_v1_default_2026_07.json"
)
EXPECTED_VERSION = "fast_tie_v1_no_indirect_2026_07"

# The frozen artifact intentionally contains only the numerical Fast-TIE
# weights.  Runtime boundary/semantic choices live here so Pipeline,
# ActionComparison, and validation scripts cannot silently construct different
# exposure configurations.
FORMAL_RUNTIME_FAST_TIE_DEFAULTS: dict[str, Any] = {
    "recoverability_mode": "request_aware_v2",
    "recoverability_total_component": "residual_over_direct",
    "recoverability_use_actual_request": True,
    "recoverability_use_entity_context": True,
    "local_exposure_mode": "boundary_aware",
    "enable_semantic_embeddings": True,
    "exposure_aggregation_level": "entity",
    "semantic_local_files_only": True,
}


def compute_config_sha256(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_fast_tie_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_FAST_TIE_CONFIG_PATH
    value = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Frozen Fast-TIE config must be a JSON object")
    validate_frozen_fast_tie_config(value)
    return value


def validate_frozen_fast_tie_config(config: dict[str, Any]) -> None:
    if config.get("estimator") != "fast_tie_v1":
        raise ValueError("Frozen Fast-TIE estimator must be fast_tie_v1")
    if config.get("estimator_type") != "lightweight_task_aware_exposure_surrogate":
        raise ValueError("Unexpected Fast-TIE estimator_type")
    if config.get("config_version") != EXPECTED_VERSION:
        raise ValueError(f"Unexpected frozen Fast-TIE config_version: {config.get('config_version')!r}")
    alpha = config.get("alpha")
    lambdas = config.get("lambda")
    if not isinstance(alpha, dict) or not isinstance(lambdas, dict):
        raise ValueError("Frozen Fast-TIE config requires alpha and lambda objects")
    expected_alpha = {"visibility": 0.4117647058823529, "recoverability": 0.29411764705882354, "semantic": 0.29411764705882354, "inference": 0.0}
    expected_lambda = {"sensitive": 0.50, "avoidable": 0.25, "joint": 0.20, "metadata": 0.05}
    for name, expected in expected_alpha.items():
        if not math.isclose(float(alpha.get(name, -1)), expected, abs_tol=1e-12):
            raise ValueError(f"Frozen Fast-TIE alpha.{name} changed")
    for name, expected in expected_lambda.items():
        if not math.isclose(float(lambdas.get(name, -1)), expected, abs_tol=1e-12):
            raise ValueError(f"Frozen Fast-TIE lambda.{name} changed")
    expected_scalars = {
        "kappa": 2.0,
        "semantic_embedding_weight": 0.70,
        "semantic_strategy_weight": 0.30,
    }
    for name, expected in expected_scalars.items():
        if not math.isclose(float(config.get(name, -1)), expected, abs_tol=1e-12):
            raise ValueError(f"Frozen Fast-TIE {name} changed")
    fast_tie_config_from_dict(config).validate()


def fast_tie_config_from_dict(config: dict[str, Any], **runtime_options: Any) -> FastTIEConfig:
    alpha = config["alpha"]
    lambdas = config["lambda"]
    values = {
        "alpha_visibility": alpha["visibility"],
        "alpha_recoverability": alpha["recoverability"],
        "alpha_semantic": alpha["semantic"],
        "alpha_inference": alpha["inference"],
        "lambda_sensitive": lambdas["sensitive"],
        "lambda_avoidable": lambdas["avoidable"],
        "lambda_joint": lambdas["joint"],
        "lambda_metadata": lambdas["metadata"],
        "kappa": config["kappa"],
        "semantic_embedding_weight": config["semantic_embedding_weight"],
        "semantic_strategy_weight": config["semantic_strategy_weight"],
    }
    values.update(runtime_options)
    return FastTIEConfig(**values)


def build_runtime_fast_tie_config(
    config: dict[str, Any] | None = None,
    *,
    config_path: str | Path | None = None,
    **runtime_options: Any,
) -> FastTIEConfig:
    """Build the one formal runtime Fast-TIE configuration.

    Numerical weights remain sourced from the frozen config.  Runtime options
    default to the request-aware/entity/real-semantic production contract and
    can be explicitly overridden by compatibility tests or legacy analyses.
    """

    frozen = config if config is not None else load_fast_tie_config(config_path)
    options = dict(FORMAL_RUNTIME_FAST_TIE_DEFAULTS)
    options.update({key: value for key, value in runtime_options.items() if value is not None})
    return fast_tie_config_from_dict(frozen, **options)


def frozen_fast_tie_metadata(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "fast_tie_config_version": str(config["config_version"]),
        "fast_tie_config_sha256": compute_config_sha256(config),
        "fast_tie_config": json.loads(json.dumps(config)),
    }
