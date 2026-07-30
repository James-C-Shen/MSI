"""Utility estimator interfaces for TE-MSI allocation."""

from __future__ import annotations

import hashlib

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, UtilityEstimate


class BaseUtilityEstimator:
    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        raise NotImplementedError


class PlaceholderUtilityEstimator(BaseUtilityEstimator):
    """Placeholder for a future dependency-coverage or surrogate utility model."""

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        del cloud_observation, policy
        return UtilityEstimate(
            utility=1.0,
            details={
                "estimator": "placeholder_utility_v1",
                "is_end_task_utility": False,
                "utility_evidence_type": "placeholder",
                "status": "placeholder",
                "message": "Local utility estimator is not implemented yet.",
            },
        )


class DependencyCoverageUtilityEstimator(BaseUtilityEstimator):
    """Deterministic utility metric over dependency-weighted visible content."""

    QUALITY = {"local": 0.0, "obfuscate": 0.65, "abstract": 0.8, "disclose": 1.0}

    def __init__(self, *, surrogate: bool = False) -> None:
        self.surrogate = bool(surrogate)

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        exposure_details = policy.exposure.details if policy.exposure is not None else {}
        request = str(exposure_details.get("minimal_cloud_request") or "")
        boundary = exposure_details.get("request_emission_consistency")
        if not request or not isinstance(boundary, dict) or not boundary.get("valid"):
            raise ValueError("Utility requires a validated final cloud request from Fast-TIE")
        if cloud_observation.request_text != request:
            raise ValueError("Utility and Fast-TIE must use the same CloudRequestArtifact")
        if cloud_observation.request_hash != hashlib.sha256(request.encode("utf-8")).hexdigest():
            raise ValueError("Utility received a mismatched cloud request hash")
        weights = [max(0.0, float(unit.task_dependency)) for unit in policy.allocated_units]
        if not any(weights):
            weights = [1.0 for _ in policy.allocated_units]
        denominator = sum(weights)
        numerator = 0.0
        for unit, weight in zip(policy.allocated_units, weights):
            action = unit.action.value
            quality = self.QUALITY.get(action, 0.0)
            if action != "local" and (not unit.visible_to_cloud or not str(unit.transformed_content or "").strip()):
                quality = 0.0
            numerator += weight * quality
        utility = numerator / denominator if denominator else 0.0
        return UtilityEstimate(
            utility=max(0.0, min(1.0, utility)),
            details={
                "estimator": (
                    "offline_dependency_coverage_surrogate_v1"
                    if self.surrogate else "dependency_coverage_utility_v1"
                ),
                "is_surrogate": self.surrogate,
                "is_end_task_utility": False,
                "utility_evidence_type": "dry_run" if self.surrogate else "dependency_surrogate",
                "minimal_cloud_request": request,
                "request_sha256": hashlib.sha256(request.encode("utf-8")).hexdigest(),
                "boundary_validated": True,
            },
        )


class OfflineUtilitySurrogate(DependencyCoverageUtilityEstimator):
    def __init__(self) -> None:
        super().__init__(surrogate=True)
