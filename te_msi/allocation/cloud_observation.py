"""Cloud-boundary materialization and observation compatibility adapters."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
import warnings

from te_msi.allocation.schemas import AllocationPolicy, AllocatedInformationUnit, CloudObservation
from te_msi.pipeline.request_builder import CloudRequestBuilder, RequestMode
from te_msi.pipeline.request_emission import CloudRequestArtifact


class CloudObservationBuilder:
    """Construct observations only after the final request is materialized."""

    def from_request_artifact(
        self,
        *,
        task: dict[str, Any],
        artifact: CloudRequestArtifact,
        allocated_units: list[AllocatedInformationUnit],
    ) -> CloudObservation:
        return CloudObservation.from_request_artifact(
            task=task,
            artifact=artifact,
            allocated_units=allocated_units,
        )

    def build_logical_observation(
        self,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
    ) -> CloudObservation:
        """Deprecated pre-request compatibility view backed by a minimal artifact."""

        artifact = CloudRequestBuilder().build(
            task=task,
            allocated_units=allocated_units,
            mode=RequestMode.MINIMAL,
            strict_validation=False,
        )
        observation = self.from_request_artifact(
            task=task,
            artifact=artifact,
            allocated_units=allocated_units,
        )
        metadata = dict(observation.metadata)
        metadata["request_boundary_source"] = "logical_pre_request_legacy"
        return replace(observation, metadata=metadata)

    def build(
        self,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
        metadata: dict[str, Any] | None = None,
    ) -> CloudObservation:
        warnings.warn(
            "CloudObservationBuilder.build() is deprecated; materialize a "
            "CloudRequestArtifact and call from_request_artifact().",
            DeprecationWarning,
            stacklevel=2,
        )
        observation = self.build_logical_observation(task, allocated_units)
        if not metadata:
            return observation
        merged = dict(observation.metadata)
        merged["omitted_untrusted_metadata_fields"] = sorted(map(str, metadata))
        return replace(observation, metadata=merged)


class BaseCloudBoundaryMaterializer:
    def materialize(
        self,
        *,
        task: dict[str, Any],
        policy: AllocationPolicy,
    ) -> tuple[CloudRequestArtifact, CloudObservation]:
        raise NotImplementedError


class MinimalCloudBoundaryMaterializer(BaseCloudBoundaryMaterializer):
    def __init__(self, builder: CloudRequestBuilder | None = None) -> None:
        self.builder = builder or CloudRequestBuilder()

    def materialize(
        self,
        *,
        task: dict[str, Any],
        policy: AllocationPolicy,
    ) -> tuple[CloudRequestArtifact, CloudObservation]:
        artifact = self.builder.build(
            task=task,
            allocated_units=policy.allocated_units,
            mode=RequestMode.MINIMAL,
            strict_validation=True,
        )
        observation = CloudObservation.from_request_artifact(
            task=task,
            artifact=artifact,
            allocated_units=policy.allocated_units,
        )
        return artifact, observation


class SourceReconstructedCloudBoundaryMaterializer(BaseCloudBoundaryMaterializer):
    def __init__(
        self,
        *,
        original_prompt: str,
        dataset: str | None = None,
        options: list[Any] | tuple[Any, ...] | None = None,
        local_placeholder_style: str = "generic",
        strict_overlap: bool = False,
        resolve_crossing_overlaps: bool = True,
        builder: CloudRequestBuilder | None = None,
    ) -> None:
        self.original_prompt = original_prompt
        self.dataset = dataset
        self.options = tuple(str(value) for value in (options or ()))
        self.local_placeholder_style = local_placeholder_style
        self.strict_overlap = strict_overlap
        self.resolve_crossing_overlaps = resolve_crossing_overlaps
        self.builder = builder or CloudRequestBuilder()

    def materialize(
        self,
        *,
        task: dict[str, Any],
        policy: AllocationPolicy,
    ) -> tuple[CloudRequestArtifact, CloudObservation]:
        artifact = self.builder.build(
            task=task,
            allocated_units=policy.allocated_units,
            mode=RequestMode.SOURCE_RECONSTRUCTED,
            original_prompt=self.original_prompt,
            dataset=self.dataset,
            options=self.options,
            local_placeholder_style=self.local_placeholder_style,
            strict_overlap=self.strict_overlap,
            resolve_crossing_overlaps=self.resolve_crossing_overlaps,
            strict_validation=True,
        )
        observation = CloudObservation.from_request_artifact(
            task=task,
            artifact=artifact,
            allocated_units=policy.allocated_units,
        )
        return artifact, observation
