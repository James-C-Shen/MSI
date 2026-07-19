"""Static registry for domain-specific dependency models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional


@dataclass
class DomainModelConfig:
    domain: str
    task_types: list[str]
    checkpoint_path: str
    parser_type: str
    privacy_profile: str
    normalizer_profile: str
    calibrator_profile: str


DOMAIN_MODEL_REGISTRY = {
    "travel": DomainModelConfig(
        domain="travel",
        task_types=["travel_planning"],
        checkpoint_path="checkpoints/travel/best_model.pt",
        parser_type="travel",
        privacy_profile="travel",
        normalizer_profile="travel",
        calibrator_profile="travel",
    ),
    "medical": DomainModelConfig(
        domain="medical",
        task_types=["medical_diagnosis"],
        checkpoint_path="checkpoints/medical/best_model.pt",
        parser_type="medical",
        privacy_profile="medical",
        normalizer_profile="medical",
        calibrator_profile="medical",
    ),
    "legal": DomainModelConfig(
        domain="legal",
        task_types=["legal_holding_selection"],
        checkpoint_path="checkpoints/legal/best_model.pt",
        parser_type="legal_casehold_template",
        privacy_profile="legal",
        normalizer_profile="legal",
        calibrator_profile="legal",
    ),
    "open_dialogue": DomainModelConfig(
        domain="open_dialogue",
        task_types=["open_ended_chat"],
        checkpoint_path="checkpoints/open_dialogue/best_model.pt",
        parser_type="generic_open_dialogue",
        privacy_profile="open_dialogue",
        normalizer_profile="generic",
        calibrator_profile="generic",
    ),
}


def _with_checkpoint_dir(config: DomainModelConfig, checkpoint_dir: Optional[str] = None) -> DomainModelConfig:
    if not checkpoint_dir:
        return config
    path = Path(checkpoint_dir) / config.domain / Path(config.checkpoint_path).name
    return replace(config, checkpoint_path=str(path))


def get_domain_config(domain: str, checkpoint_dir: Optional[str] = None) -> DomainModelConfig:
    """Return config for a known domain."""
    if domain not in DOMAIN_MODEL_REGISTRY:
        known = ", ".join(sorted(DOMAIN_MODEL_REGISTRY))
        raise ValueError(f"Unknown domain={domain!r}. Known domains: {known}")
    return _with_checkpoint_dir(DOMAIN_MODEL_REGISTRY[domain], checkpoint_dir)


def get_domain_config_by_task_type(task_type: str, checkpoint_dir: Optional[str] = None) -> DomainModelConfig:
    """Return config matching a task type."""
    for config in DOMAIN_MODEL_REGISTRY.values():
        if task_type in config.task_types:
            return _with_checkpoint_dir(config, checkpoint_dir)
    raise ValueError(f"Unknown task_type={task_type!r}; no domain model is registered")


def ensure_checkpoint_exists(config: DomainModelConfig) -> None:
    """Raise a clear error when a domain checkpoint has not been trained yet."""
    if not Path(config.checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found for domain={config.domain}. "
            f"Please train it first at {config.checkpoint_path}"
        )
