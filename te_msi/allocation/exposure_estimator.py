"""Exposure estimator interfaces for TE-MSI allocation."""

from __future__ import annotations

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, ExposureEstimate


class BaseExposureEstimator:
    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> ExposureEstimate:
        raise NotImplementedError


class PlaceholderExposureEstimator(BaseExposureEstimator):
    """Placeholder for the future True Information Exposure estimator."""

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> ExposureEstimate:
        del cloud_observation, policy
        return ExposureEstimate(
            total_exposure=0.0,
            details={
                "status": "placeholder",
                "message": "True Information Exposure estimator is not implemented yet.",
            },
        )
