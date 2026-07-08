"""Utility estimator interfaces for TE-MSI allocation."""

from __future__ import annotations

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
                "status": "placeholder",
                "message": "Local utility estimator is not implemented yet.",
            },
        )
