"""Exposure estimator interface and placeholder implementation.

Provides a base class for True Information Exposure (TIE) estimation and
a placeholder that returns zero exposure so the pipeline can run end-to-end.
"""

from __future__ import annotations

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, ExposureEstimate


class BaseExposureEstimator:
    """Abstract interface for exposure estimation."""

    def estimate(
        self,
        cloud_observation: CloudObservation,
        policy: AllocationPolicy,
    ) -> ExposureEstimate:
        """Estimate information exposure for the given cloud observation and policy."""
        raise NotImplementedError


class PlaceholderExposureEstimator(BaseExposureEstimator):
    """Placeholder estimator – always returns 0.0.

    TODO: Replace with TIE (True Information Exposure) implementation.
    """

    def estimate(
        self,
        cloud_observation: CloudObservation,
        policy: AllocationPolicy,
    ) -> ExposureEstimate:
        """Return zero-exposure placeholder."""
        return ExposureEstimate(
            total_exposure=0.0,
            details={
                "status": "placeholder",
                "message": "True Information Exposure estimator is not implemented yet.",
            },
        )
