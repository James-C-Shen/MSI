"""Dataclass schemas for TE-MSI allocation and pipeline results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from te_msi.allocation.actions import InformationAction


@dataclass
class ActionCandidate:
    """A single candidate action for one information unit."""

    unit_id: str
    action: InformationAction
    transformed_content: str | None
    visible_to_cloud: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "action": self.action.value,
            "transformed_content": self.transformed_content,
            "visible_to_cloud": self.visible_to_cloud,
            "metadata": self.metadata,
        }


@dataclass
class AllocatedInformationUnit:
    """An information unit with its chosen action and transformed content."""

    unit_id: str
    raw_content: str
    semantic_category: str
    privacy_risk: float
    task_dependency: float
    action: InformationAction
    transformed_content: str | None
    visible_to_cloud: bool
    span: tuple[int, int] | list[int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "raw_content": self.raw_content,
            "semantic_category": self.semantic_category,
            "privacy_risk": self.privacy_risk,
            "task_dependency": self.task_dependency,
            "action": self.action.value,
            "transformed_content": self.transformed_content,
            "visible_to_cloud": self.visible_to_cloud,
            "span": self.span,
            "metadata": self.metadata,
        }


@dataclass
class CloudObservation:
    """The observation constructed for cloud model consumption.

    Only contains information units where visible_to_cloud=True.
    """

    task: dict[str, Any]
    visible_information_units: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "visible_information_units": self.visible_information_units,
            "metadata": self.metadata,
        }


@dataclass
class ExposureEstimate:
    """Estimated information exposure for a given allocation policy."""

    total_exposure: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_exposure": self.total_exposure,
            "details": self.details,
        }


@dataclass
class UtilityEstimate:
    """Estimated utility for a given allocation policy."""

    utility: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "utility": self.utility,
            "details": self.details,
        }


@dataclass
class AllocationPolicy:
    """A complete allocation policy with exposure and utility estimates."""

    name: str
    allocated_units: list[AllocatedInformationUnit]
    exposure: ExposureEstimate | None = None
    utility: UtilityEstimate | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "allocated_units": [u.to_dict() for u in self.allocated_units],
            "exposure": self.exposure.to_dict() if self.exposure else None,
            "utility": self.utility.to_dict() if self.utility else None,
            "metadata": self.metadata,
        }


@dataclass
class TEMSIPipelineResult:
    """Complete TE-MSI pipeline result."""

    task: dict[str, Any]
    prompt: str
    information_units: list[dict[str, Any]]
    allocation_policy: dict[str, Any]
    cloud_observation: dict[str, Any]
    minimal_cloud_request: str
    cloud_response: str
    final_response: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "prompt": self.prompt,
            "information_units": self.information_units,
            "allocation_policy": self.allocation_policy,
            "cloud_observation": self.cloud_observation,
            "minimal_cloud_request": self.minimal_cloud_request,
            "cloud_response": self.cloud_response,
            "final_response": self.final_response,
            "metadata": self.metadata,
        }
