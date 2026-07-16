"""Exposure estimator interfaces for TE-MSI allocation."""

from __future__ import annotations

from typing import Any

from te_msi.allocation.cloud_observation import BaseCloudBoundaryMaterializer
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


class RequestBoundFastTIEExposureEstimator(BaseExposureEstimator):
    """Run Fast-TIE against the exact request later used by Utility/cloud."""

    def __init__(
        self,
        estimator: Any,
        task: dict[str, Any],
        information_units: list[dict[str, Any]],
        boundary_materializer: BaseCloudBoundaryMaterializer,
    ) -> None:
        self.estimator = estimator
        self.task = task
        self.information_units = information_units
        self.boundary_materializer = boundary_materializer
        self.calls = 0

    def materialize_boundary(
        self,
        task: dict[str, Any],
        policy: AllocationPolicy,
    ) -> tuple[Any, CloudObservation]:
        return self.boundary_materializer.materialize(task=task, policy=policy)

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> ExposureEstimate:
        from te_msi.pipeline.request_emission import enforce_cloud_boundary_consistency

        boundary = enforce_cloud_boundary_consistency(
            policy,
            cloud_observation,
            cloud_observation.request_text,
            cloud_observation.emission_manifest,
        )
        result = self.estimator.estimate(
            task=self.task,
            information_units=self.information_units,
            allocation_policy=policy,
            cloud_observation=cloud_observation,
            minimal_cloud_request=cloud_observation.request_text,
            emission_manifest=cloud_observation.emission_manifest,
        )
        self.calls += 1
        return ExposureEstimate(
            total_exposure=float(result.total_exposure),
            details={
                "estimator": "fast_tie",
                "fast_tie": result.to_dict(),
                "minimal_cloud_request": cloud_observation.request_text,
                "request_hash": cloud_observation.request_hash,
                "request_mode": cloud_observation.request_mode,
                "request_emission_manifest": [
                    record.to_dict() for record in cloud_observation.emission_manifest
                ],
                "request_emission_consistency": boundary.to_dict(),
            },
        )
