"""Serializable schemas for TE-MSI allocation and pipeline outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from te_msi.allocation.actions import InformationAction


def _enum_value(value: Any) -> Any:
    if isinstance(value, InformationAction):
        return value.value
    return value


@dataclass
class ActionCandidate:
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
            "metadata": dict(self.metadata),
        }


@dataclass
class AllocatedInformationUnit:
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
    mention_id: str | None = None
    entity_group_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        span = list(self.span) if self.span is not None else None
        return {
            "unit_id": self.unit_id,
            "mention_id": self.mention_id or self.unit_id,
            "entity_group_id": self.entity_group_id or self.metadata.get("entity_group_id") or self.unit_id,
            "raw_content": self.raw_content,
            "semantic_category": self.semantic_category,
            "privacy_risk": float(self.privacy_risk),
            "task_dependency": float(self.task_dependency),
            "action": self.action.value,
            "transformed_content": self.transformed_content,
            "visible_to_cloud": self.visible_to_cloud,
            "span": span,
            "metadata": dict(self.metadata),
        }


@dataclass
class CloudObservation:
    task: dict[str, Any]
    visible_information_units: list[dict[str, Any]]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": dict(self.task),
            "visible_information_units": [dict(unit) for unit in self.visible_information_units],
            "metadata": dict(self.metadata),
        }


@dataclass
class ExposureEstimate:
    total_exposure: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_exposure": float(self.total_exposure),
            "details": dict(self.details),
        }


@dataclass
class UtilityEstimate:
    utility: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "utility": float(self.utility),
            "details": dict(self.details),
        }


@dataclass
class AllocationPolicy:
    name: str
    allocated_units: list[AllocatedInformationUnit]
    exposure: ExposureEstimate | None = None
    utility: UtilityEstimate | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "allocated_units": [unit.to_dict() for unit in self.allocated_units],
            "exposure": self.exposure.to_dict() if self.exposure else None,
            "utility": self.utility.to_dict() if self.utility else None,
            "metadata": {key: _enum_value(value) for key, value in self.metadata.items()},
        }


@dataclass
class TEMSIPipelineResult:
    task: dict[str, Any]
    prompt: str
    information_units: list[dict[str, Any]]
    allocation_policy: dict[str, Any]
    cloud_observation: dict[str, Any]
    minimal_cloud_request: str
    cloud_response: str
    final_response: str
    metadata: dict[str, Any]
    action_candidates_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": dict(self.task),
            "prompt": self.prompt,
            "information_units": [dict(unit) for unit in self.information_units],
            "action_candidates_summary": dict(self.action_candidates_summary),
            "allocation_policy": dict(self.allocation_policy),
            "cloud_observation": dict(self.cloud_observation),
            "minimal_cloud_request": self.minimal_cloud_request,
            "cloud_response": self.cloud_response,
            "final_response": self.final_response,
            "metadata": dict(self.metadata),
        }
