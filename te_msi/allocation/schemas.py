"""Serializable schemas for TE-MSI allocation and pipeline outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from te_msi.allocation.actions import InformationAction, normalize_action

if TYPE_CHECKING:
    from te_msi.pipeline.request_emission import CloudRequestArtifact, EmissionRecord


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

    def __post_init__(self) -> None:
        self.action = normalize_action(self.action)
        if self.action is InformationAction.LOCAL:
            if self.visible_to_cloud:
                raise ValueError("LOCAL ActionCandidate cannot be visible_to_cloud")
            self.transformed_content = None
        elif not self.visible_to_cloud:
            raise ValueError(f"{self.action.value.upper()} ActionCandidate must be visible_to_cloud")
        elif self.action is InformationAction.DISCLOSE and self.transformed_content is not None:
            # A source-reconstruction unit may represent an empty structural
            # span. Disclosing it is valid (and is a no-op); only transformed
            # actions need non-empty replacement text.
            return
        elif not str(self.transformed_content or "").strip():
            raise ValueError(f"{self.action.value.upper()} ActionCandidate requires transformed_content")

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "action": self.action.value,
            "transformed_content": self.transformed_content,
            "visible_to_cloud": self.visible_to_cloud,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ActionCandidate":
        action = normalize_action(payload.get("action"))
        return cls(
            unit_id=str(payload.get("unit_id", payload.get("id", ""))),
            action=action,
            transformed_content=payload.get("transformed_content"),
            visible_to_cloud=bool(payload.get("visible_to_cloud", action is not InformationAction.LOCAL)),
            metadata=dict(payload.get("metadata") or {}),
        )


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

    def __post_init__(self) -> None:
        self.action = normalize_action(self.action)
        if self.action is InformationAction.LOCAL:
            if self.visible_to_cloud:
                raise ValueError("LOCAL information must not be visible_to_cloud")
            self.transformed_content = None
            return
        if not self.visible_to_cloud:
            raise ValueError(f"{self.action.value.upper()} information must be visible_to_cloud")
        if self.action is InformationAction.DISCLOSE:
            if self.transformed_content is None:
                self.transformed_content = self.raw_content
            elif self.transformed_content != self.raw_content:
                raise ValueError("DISCLOSE transformed_content must equal raw_content")
            return
        if not str(self.transformed_content or "").strip():
            raise ValueError(f"{self.action.value.upper()} information requires transformed_content")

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

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AllocatedInformationUnit":
        metadata = dict(payload.get("metadata") or {})
        action = normalize_action(payload.get("action"))
        return cls(
            unit_id=str(payload.get("unit_id", payload.get("id", payload.get("uid", "")))),
            mention_id=payload.get("mention_id"),
            entity_group_id=payload.get("entity_group_id"),
            raw_content=str(payload.get("raw_content", payload.get("text", "")) or ""),
            semantic_category=str(payload.get("semantic_category", payload.get("category", "unknown"))),
            privacy_risk=float(payload.get("privacy_risk", payload.get("sensitivity", 0.0)) or 0.0),
            task_dependency=float(payload.get("task_dependency", payload.get("dependency", 0.0)) or 0.0),
            action=action,
            transformed_content=payload.get("transformed_content"),
            visible_to_cloud=bool(payload.get("visible_to_cloud", action is not InformationAction.LOCAL)),
            span=payload.get("span"),
            metadata=metadata,
        )


@dataclass(frozen=True)
class CloudObservation:
    task: dict[str, Any]
    request_text: str
    request_hash: str
    request_mode: str
    visible_information_units: tuple[dict[str, Any], ...]
    emission_manifest: tuple["EmissionRecord", ...]
    metadata: dict[str, Any]

    @classmethod
    def from_request_artifact(
        cls,
        *,
        task: dict[str, Any],
        artifact: "CloudRequestArtifact",
        allocated_units: list[AllocatedInformationUnit],
    ) -> "CloudObservation":
        unit_by_id = {str(unit.unit_id): unit for unit in allocated_units}
        record_by_id = {record.unit_id: record for record in artifact.emission_manifest}
        visible: list[dict[str, Any]] = []
        seen: set[tuple[str, tuple[int, int] | None, str | None]] = set()
        actual_statuses = {
            "emitted", "emitted_via_equivalent_mention",
            "emitted_via_visible_parent", "merged_with_equivalent_unit",
        }
        for record in artifact.emission_manifest:
            if record.emission_status not in actual_statuses:
                continue
            representative_id = (
                record.merged_into_unit_id
                or record.suppressed_by_unit_id
                or record.unit_id
            )
            representative = record_by_id.get(representative_id, record)
            emitted_text = representative.emitted_text or record.emitted_text
            request_span = representative.request_span or record.request_span
            key = (representative_id, request_span, emitted_text)
            if not emitted_text or request_span is None or key in seen:
                continue
            seen.add(key)
            unit = unit_by_id.get(representative_id) or unit_by_id.get(record.unit_id)
            if unit is None:
                continue
            visible.append({
                "id": representative_id,
                "mention_id": representative.mention_id,
                "entity_group_id": representative.entity_group_id,
                "content": emitted_text,
                "semantic_category": unit.semantic_category,
                "action": unit.action.value,
                "privacy_risk": float(unit.privacy_risk),
                "task_dependency": float(unit.task_dependency),
                "request_span": list(request_span),
                "emission_status": representative.emission_status,
            })
        actions = {action.value: 0 for action in InformationAction}
        for unit in allocated_units:
            actions[unit.action.value] += 1
        status_counts: dict[str, int] = {}
        for record in artifact.emission_manifest:
            status_counts[record.emission_status] = status_counts.get(record.emission_status, 0) + 1
        safe_task = {
            key: task[key] for key in ("domain", "task_type")
            if task.get(key) is not None
        }
        metadata = {
            "num_total_units": len(allocated_units),
            "num_logically_visible_units": sum(unit.visible_to_cloud for unit in allocated_units),
            "num_actually_emitted_units": sum(
                record.emission_status in actual_statuses for record in artifact.emission_manifest
            ),
            "num_unique_emissions": len(visible),
            # Compatibility key; its meaning is now actual unique emissions.
            "num_visible_units": len(visible),
            "actions": actions,
            "emission_status_counts": status_counts,
            "request_hash": artifact.request_hash,
            "request_mode": artifact.request_mode,
            "request_boundary_source": "cloud_request_artifact",
        }
        return cls(
            task=safe_task,
            request_text=artifact.request_text,
            request_hash=artifact.request_hash,
            request_mode=artifact.request_mode,
            visible_information_units=tuple(visible),
            emission_manifest=artifact.emission_manifest,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": dict(self.task),
            "request_text": self.request_text,
            "request_hash": self.request_hash,
            "request_mode": self.request_mode,
            "visible_information_units": [dict(unit) for unit in self.visible_information_units],
            "emission_manifest": [record.to_dict() for record in self.emission_manifest],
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

    @property
    def action_map(self) -> dict[str, InformationAction]:
        return {unit.unit_id: unit.action for unit in self.allocated_units}

    @property
    def support_unit_ids(self) -> list[str]:
        return [
            unit.unit_id for unit in self.allocated_units
            if unit.action is not InformationAction.LOCAL
        ]

    @property
    def support_size(self) -> int:
        return len(self.support_unit_ids)

    def satisfies_utility(self, threshold: float) -> bool:
        return self.utility is not None and float(self.utility.utility) >= float(threshold)

    @property
    def has_end_task_utility(self) -> bool:
        details = self.utility.details if self.utility is not None else {}
        return isinstance(details, dict) and bool(details.get("is_end_task_utility", False))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "action_map": {
                unit_id: action.value for unit_id, action in self.action_map.items()
            },
            "support_unit_ids": self.support_unit_ids,
            "support_size": self.support_size,
            "allocated_units": [unit.to_dict() for unit in self.allocated_units],
            "exposure": self.exposure.to_dict() if self.exposure else None,
            "utility": self.utility.to_dict() if self.utility else None,
            "metadata": {key: _enum_value(value) for key, value in self.metadata.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AllocationPolicy":
        exposure_payload = payload.get("exposure")
        utility_payload = payload.get("utility")
        return cls(
            name=str(payload.get("name", "loaded_policy")),
            allocated_units=[
                AllocatedInformationUnit.from_dict(unit)
                for unit in payload.get("allocated_units", [])
            ],
            exposure=(
                ExposureEstimate(
                    total_exposure=float(exposure_payload.get("total_exposure", 0.0)),
                    details=dict(exposure_payload.get("details") or {}),
                ) if isinstance(exposure_payload, dict) else None
            ),
            utility=(
                UtilityEstimate(
                    utility=float(utility_payload.get("utility", 0.0)),
                    details=dict(utility_payload.get("details") or {}),
                ) if isinstance(utility_payload, dict) else None
            ),
            metadata=dict(payload.get("metadata") or {}),
        )


class MSIStatus(str, Enum):
    EXACT = "exact"
    APPROXIMATE = "approximate"
    INFEASIBLE = "infeasible"
    UNEVALUATED = "unevaluated"


@dataclass
class MSISearchOutcome:
    selected_policy: AllocationPolicy
    msi_policy: AllocationPolicy | None
    fallback_policy: AllocationPolicy | None
    status: MSIStatus
    utility_threshold: float
    evaluated_states: int
    evaluated_feasible_states: int
    search_complete: bool
    optimality_guarantee: bool
    optimality_scope: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = MSIStatus(self.status)
        if self.feasible:
            if self.msi_policy is None or self.fallback_policy is not None:
                raise ValueError("A feasible MSI outcome requires only msi_policy")
            if self.selected_policy is not self.msi_policy:
                raise ValueError("selected_policy must be msi_policy for feasible outcomes")
            if not self.msi_policy.has_end_task_utility:
                raise ValueError("MSI policy requires explicit end-task utility evidence")
            if not self.msi_policy.satisfies_utility(self.utility_threshold):
                raise ValueError("MSI policy must satisfy the utility threshold")
        else:
            if self.msi_policy is not None:
                raise ValueError("Infeasible/unevaluated outcomes cannot contain msi_policy")
            if self.fallback_policy is not None and self.selected_policy is not self.fallback_policy:
                raise ValueError("selected_policy must be fallback_policy")
        if self.optimality_guarantee and not self.search_complete:
            raise ValueError("Optimality guarantee requires complete search")

    @property
    def feasible(self) -> bool:
        return self.status in {MSIStatus.EXACT, MSIStatus.APPROXIMATE}

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_policy": self.selected_policy.to_dict(),
            "msi_policy": self.msi_policy.to_dict() if self.msi_policy else None,
            "fallback_policy": self.fallback_policy.to_dict() if self.fallback_policy else None,
            "status": self.status.value,
            "utility_threshold": float(self.utility_threshold),
            "evaluated_states": int(self.evaluated_states),
            "evaluated_feasible_states": int(self.evaluated_feasible_states),
            "search_complete": bool(self.search_complete),
            "optimality_guarantee": bool(self.optimality_guarantee),
            "optimality_scope": self.optimality_scope,
            "metadata": dict(self.metadata),
        }


@dataclass
class MSIRepresentation:
    policy_name: str
    status: MSIStatus
    action_map: dict[str, InformationAction]
    logical_support_unit_ids: list[str]
    emitted_support_unit_ids: list[str]
    visible_representations: list[dict[str, Any]]
    request_hash: str | None
    total_exposure: float
    utility: float
    utility_threshold: float
    communication_cost: float | None = None
    search_algorithm: str | None = None
    evaluated_states: int | None = None
    optimality_scope: str | None = None
    optimality_guarantee: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    definition_version: str = "action_conditioned_minimum_exposure_v1"

    def __post_init__(self) -> None:
        self.status = MSIStatus(self.status)
        if self.status not in {MSIStatus.EXACT, MSIStatus.APPROXIMATE}:
            raise ValueError("MSIRepresentation requires an exact or approximate outcome")
        if self.definition_version != "action_conditioned_minimum_exposure_v1":
            raise ValueError("Unsupported MSI definition_version")
        self.action_map = {
            str(unit_id): normalize_action(action) for unit_id, action in self.action_map.items()
        }

    @property
    def support_size(self) -> int:
        return len(self.logical_support_unit_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "definition_version": self.definition_version,
            "policy_name": self.policy_name,
            "status": self.status.value,
            "action_map": {key: value.value for key, value in self.action_map.items()},
            "logical_support_unit_ids": list(self.logical_support_unit_ids),
            "emitted_support_unit_ids": list(self.emitted_support_unit_ids),
            "support_size": self.support_size,
            "visible_representations": [dict(item) for item in self.visible_representations],
            "request_hash": self.request_hash,
            "total_exposure": float(self.total_exposure),
            "utility": float(self.utility),
            "utility_threshold": float(self.utility_threshold),
            "communication_cost": self.communication_cost,
            "search_algorithm": self.search_algorithm,
            "evaluated_states": self.evaluated_states,
            "optimality_scope": self.optimality_scope,
            "optimality_guarantee": bool(self.optimality_guarantee),
            "metadata": dict(self.metadata),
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
    request_emission_manifest: list[dict[str, Any]] = field(default_factory=list)
    request_emission_consistency: dict[str, Any] = field(default_factory=dict)
    msi_status: str = MSIStatus.UNEVALUATED.value
    msi_representation: dict[str, Any] | None = None
    search_outcome: dict[str, Any] = field(default_factory=dict)
    selected_policy_role: str = "unevaluated_policy"
    fallback_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": dict(self.task),
            "prompt": self.prompt,
            "information_units": [dict(unit) for unit in self.information_units],
            "action_candidates_summary": dict(self.action_candidates_summary),
            "allocation_policy": dict(self.allocation_policy),
            "cloud_observation": dict(self.cloud_observation),
            "minimal_cloud_request": self.minimal_cloud_request,
            "request_emission_manifest": [dict(record) for record in self.request_emission_manifest],
            "request_emission_consistency": dict(self.request_emission_consistency),
            "msi_status": self.msi_status,
            "msi_representation": dict(self.msi_representation) if self.msi_representation else None,
            "search_outcome": dict(self.search_outcome),
            "selected_policy_role": self.selected_policy_role,
            "fallback_policy": dict(self.fallback_policy) if self.fallback_policy else None,
            "cloud_response": self.cloud_response,
            "final_response": self.final_response,
            "metadata": dict(self.metadata),
        }
