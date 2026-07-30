"""TE-MSI allocation primitives with cycle-safe lazy public imports."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from te_msi.allocation.actions import (
    InformationAction,
    action_branch_for_unit,
    action_value,
    is_numeric_information_unit,
    normalize_action,
)


_EXPORTS = {
    "ActionCandidateGenerator": ("te_msi.allocation.candidate_generator", "ActionCandidateGenerator"),
    "CloudObservationBuilder": ("te_msi.allocation.cloud_observation", "CloudObservationBuilder"),
    "BaseCloudBoundaryMaterializer": ("te_msi.allocation.cloud_observation", "BaseCloudBoundaryMaterializer"),
    "MinimalCloudBoundaryMaterializer": ("te_msi.allocation.cloud_observation", "MinimalCloudBoundaryMaterializer"),
    "SourceReconstructedCloudBoundaryMaterializer": ("te_msi.allocation.cloud_observation", "SourceReconstructedCloudBoundaryMaterializer"),
    "BaseExposureEstimator": ("te_msi.allocation.exposure_estimator", "BaseExposureEstimator"),
    "PlaceholderExposureEstimator": ("te_msi.allocation.exposure_estimator", "PlaceholderExposureEstimator"),
    "RequestBoundFastTIEExposureEstimator": ("te_msi.allocation.exposure_estimator", "RequestBoundFastTIEExposureEstimator"),
    "AbstractClinicalPolicy": ("te_msi.allocation.policy_library", "AbstractClinicalPolicy"),
    "AllDisclosePolicy": ("te_msi.allocation.policy_library", "AllDisclosePolicy"),
    "BaseRulePolicy": ("te_msi.allocation.policy_library", "BaseRulePolicy"),
    "BootstrapPolicyWrapper": ("te_msi.allocation.policy_library", "BootstrapPolicyWrapper"),
    "PrivacyFirstPolicy": ("te_msi.allocation.policy_library", "PrivacyFirstPolicy"),
    "UtilityFirstPolicy": ("te_msi.allocation.policy_library", "UtilityFirstPolicy"),
    "build_policy_from_rule": ("te_msi.allocation.policy_library", "build_policy_from_rule"),
    "get_default_policies": ("te_msi.allocation.policy_library", "get_default_policies"),
    "ActionCandidate": ("te_msi.allocation.schemas", "ActionCandidate"),
    "AllocatedInformationUnit": ("te_msi.allocation.schemas", "AllocatedInformationUnit"),
    "AllocationPolicy": ("te_msi.allocation.schemas", "AllocationPolicy"),
    "CloudObservation": ("te_msi.allocation.schemas", "CloudObservation"),
    "ExposureEstimate": ("te_msi.allocation.schemas", "ExposureEstimate"),
    "MSIStatus": ("te_msi.allocation.schemas", "MSIStatus"),
    "MSISearchOutcome": ("te_msi.allocation.schemas", "MSISearchOutcome"),
    "MSIRepresentation": ("te_msi.allocation.schemas", "MSIRepresentation"),
    "TEMSIPipelineResult": ("te_msi.allocation.schemas", "TEMSIPipelineResult"),
    "UtilityEstimate": ("te_msi.allocation.schemas", "UtilityEstimate"),
    "materialize_msi_representation": ("te_msi.allocation.msi_representation", "materialize_msi_representation"),
    "InfeasibleMSIError": ("te_msi.allocation.msi_representation", "InfeasibleMSIError"),
    "UnevaluatedMSIError": ("te_msi.allocation.msi_representation", "UnevaluatedMSIError"),
    "BaseConstrainedActionSearcher": ("te_msi.allocation.searcher", "BaseConstrainedActionSearcher"),
    "BootstrapConstrainedActionSearcher": ("te_msi.allocation.searcher", "BootstrapConstrainedActionSearcher"),
    "OperationalizePriorityQueueSearcher": ("te_msi.allocation.searcher", "OperationalizePriorityQueueSearcher"),
    "compute_simple_exposure": ("te_msi.allocation.simple_exposure", "compute_simple_exposure"),
    "TransformResult": ("te_msi.allocation.transforms", "TransformResult"),
    "abstract_information_unit": ("te_msi.allocation.transforms", "abstract_information_unit"),
    "obfuscate_information_unit": ("te_msi.allocation.transforms", "obfuscate_information_unit"),
    "transform_information_unit": ("te_msi.allocation.transforms", "transform_information_unit"),
    "BaseUtilityEstimator": ("te_msi.allocation.utility_estimator", "BaseUtilityEstimator"),
    "DependencyCoverageUtilityEstimator": ("te_msi.allocation.utility_estimator", "DependencyCoverageUtilityEstimator"),
    "OfflineUtilitySurrogate": ("te_msi.allocation.utility_estimator", "OfflineUtilitySurrogate"),
    "PlaceholderUtilityEstimator": ("te_msi.allocation.utility_estimator", "PlaceholderUtilityEstimator"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute = target
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


__all__ = [
    "InformationAction",
    "normalize_action",
    "action_value",
    "is_numeric_information_unit",
    "action_branch_for_unit",
    *_EXPORTS,
]
