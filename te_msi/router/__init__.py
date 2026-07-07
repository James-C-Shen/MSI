"""Domain routing utilities for multi-domain dependency inference."""

from te_msi.router.domain_detector import DomainDetectionResult, detect_domain
from te_msi.router.model_registry import DomainModelConfig, get_domain_config, get_domain_config_by_task_type

__all__ = [
    "DomainDetectionResult",
    "DomainModelConfig",
    "detect_domain",
    "get_domain_config",
    "get_domain_config_by_task_type",
]
