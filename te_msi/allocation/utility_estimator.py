"""Utility estimator interface and placeholder implementation.

Provides a base class for local utility estimation and a placeholder that
always returns 1.0 so the pipeline can run end-to-end.
"""

from __future__ import annotations

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, UtilityEstimate


class BaseUtilityEstimator:
    """Abstract interface for utility estimation."""

    def estimate(
        self,
        cloud_observation: CloudObservation,
        policy: AllocationPolicy,
    ) -> UtilityEstimate:
        """Estimate task utility for the given cloud observation and policy."""
        raise NotImplementedError


class PlaceholderUtilityEstimator(BaseUtilityEstimator):
    """Placeholder estimator – always returns utility=1.0.

    TODO: Replace with dependency-coverage / local surrogate model.
    """

    def estimate(
        self,
        cloud_observation: CloudObservation,
        policy: AllocationPolicy,
    ) -> UtilityEstimate:
        """Return max-utility placeholder (satisfies any threshold)."""
        return UtilityEstimate(
            utility=1.0,
            details={
                "status": "placeholder",
                "message": "Local utility estimator is not implemented yet.",
            },
        )
