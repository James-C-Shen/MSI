"""Materialize the action-conditioned minimum-exposure cloud representation."""

from __future__ import annotations

import hashlib
from typing import Any

from te_msi.allocation.schemas import (
    CloudObservation,
    MSIRepresentation,
    MSISearchOutcome,
    MSIStatus,
)
from te_msi.pipeline.request_emission import EMITTED_STATUSES, EmissionRecord


class InfeasibleMSIError(RuntimeError):
    """Raised when no end-task-feasible policy is available."""


class UnevaluatedMSIError(RuntimeError):
    """Raised when end-task utility evidence is unavailable."""


def _record_payload(record: Any) -> dict[str, Any]:
    if isinstance(record, EmissionRecord):
        return record.to_dict()
    if hasattr(record, "to_dict"):
        return dict(record.to_dict())
    return dict(record)


def materialize_msi_representation(
    *,
    outcome: MSISearchOutcome,
    cloud_observation: CloudObservation,
    utility_threshold: float,
    request_artifact: Any | None = None,
    request_text: str | None = None,
    request_hash: str | None = None,
    emission_manifest: list[Any] | tuple[Any, ...] | None = None,
    communication_cost: float | None = None,
) -> MSIRepresentation:
    if outcome.status is MSIStatus.INFEASIBLE:
        raise InfeasibleMSIError("An infeasible search outcome has no MSI representation")
    if outcome.status is MSIStatus.UNEVALUATED:
        raise UnevaluatedMSIError("End-task utility was not evaluated")
    policy = outcome.msi_policy
    if policy is None:
        raise ValueError("A feasible search outcome must contain msi_policy")
    if not policy.satisfies_utility(utility_threshold):
        raise InfeasibleMSIError("MSI policy does not satisfy the utility threshold")
    if not policy.has_end_task_utility:
        raise UnevaluatedMSIError("MSI policy lacks end-task utility evidence")
    if policy.exposure is None or policy.utility is None:
        raise ValueError("MSI policy requires both exposure and utility estimates")

    manifest = emission_manifest
    if manifest is None and request_artifact is not None:
        manifest = getattr(request_artifact, "emission_manifest", None)
    if manifest is None:
        manifest = cloud_observation.emission_manifest

    emitted_ids: list[str] = []
    seen_representatives: set[str] = set()
    representative_mapping: dict[str, str] = {}
    for item in manifest or ():
        record = _record_payload(item)
        unit_id = str(record.get("unit_id") or "")
        representative_id = str(
            record.get("merged_into_unit_id")
            or record.get("suppressed_by_unit_id")
            or unit_id
        )
        if representative_id != unit_id:
            representative_mapping[unit_id] = representative_id
        if str(record.get("emission_status")) not in EMITTED_STATUSES:
            continue
        if representative_id in seen_representatives:
            continue
        seen_representatives.add(representative_id)
        emitted_ids.append(representative_id)

    emitted_source = "emission_manifest"
    if not manifest:
        emitted_source = "cloud_observation_fallback"
        emitted_ids = []
        for item in cloud_observation.visible_information_units:
            unit_id = str(item.get("unit_id", item.get("id", "")))
            if unit_id and unit_id not in emitted_ids:
                emitted_ids.append(unit_id)

    resolved_hash = (
        getattr(request_artifact, "request_hash", None)
        or cloud_observation.request_hash
        or request_hash
    )
    if not resolved_hash and request_text is not None:
        resolved_hash = hashlib.sha256(request_text.encode("utf-8")).hexdigest()

    if communication_cost is None:
        details = policy.exposure.details if isinstance(policy.exposure.details, dict) else {}
        candidate = details.get("communication_cost")
        if candidate is not None:
            communication_cost = float(candidate)

    return MSIRepresentation(
        policy_name=policy.name,
        status=outcome.status,
        action_map=policy.action_map,
        logical_support_unit_ids=policy.support_unit_ids,
        emitted_support_unit_ids=emitted_ids,
        visible_representations=[dict(item) for item in cloud_observation.visible_information_units],
        request_hash=resolved_hash,
        total_exposure=float(policy.exposure.total_exposure),
        utility=float(policy.utility.utility),
        utility_threshold=float(utility_threshold),
        communication_cost=communication_cost,
        search_algorithm=str(policy.metadata.get("search_algorithm") or "") or None,
        evaluated_states=outcome.evaluated_states,
        optimality_scope=outcome.optimality_scope,
        optimality_guarantee=outcome.optimality_guarantee,
        metadata={
            "definition": "minimum_true-information-exposure subject_to_end-task-utility",
            "optimization_variable": "allocation_policy",
            "optimized_representation": "cloud_visible_representation",
            "support_definition": "non_local_information_units",
            "minimum_refers_to": "true_information_exposure",
            "minimum_does_not_refer_to": "support_set_cardinality",
            "emitted_support_source": emitted_source,
            "representative_mapping": representative_mapping,
        },
    )
