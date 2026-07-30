"""Canonical request-artifact schemas and cloud-boundary validation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any

from te_msi.allocation.actions import InformationAction, normalize_action


EMITTED_STATUSES = {
    "emitted", "emitted_via_equivalent_mention", "emitted_via_visible_parent",
    "merged_with_equivalent_unit",
}
VISIBLE_EXPLAINED_STATUSES = EMITTED_STATUSES | {
    "suppressed_by_parent", "suppressed_by_overlap_resolution",
}


@dataclass(frozen=True)
class EmissionRecord(Mapping[str, Any]):
    unit_id: str
    mention_id: str
    entity_group_id: str
    action: InformationAction
    visible_to_cloud: bool
    source_span: tuple[int, int] | None
    request_span: tuple[int, int] | None
    raw_content: str
    transformed_content: str | None
    emitted_text: str | None
    emission_status: str
    emission_reason: str
    semantic_category: str = "unknown"
    overlap_component_id: str | None = None
    suppressed_by_unit_id: str | None = None
    merged_into_unit_id: str | None = None
    source_occurrence_count: int = 0
    request_occurrence_count: int = 0
    origin: str = "source_prompt"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "unit_id": self.unit_id,
            "mention_id": self.mention_id,
            "entity_group_id": self.entity_group_id,
            "action": self.action.value,
            "visible_to_cloud": self.visible_to_cloud,
            "source_span": list(self.source_span) if self.source_span is not None else None,
            "request_span": list(self.request_span) if self.request_span is not None else None,
            "raw_content": self.raw_content,
            "transformed_content": self.transformed_content,
            "emitted_text": self.emitted_text,
            "emission_status": self.emission_status,
            "emission_reason": self.emission_reason,
            "semantic_category": self.semantic_category,
            "overlap_component_id": self.overlap_component_id,
            "suppressed_by_unit_id": self.suppressed_by_unit_id,
            "merged_into_unit_id": self.merged_into_unit_id,
            "source_occurrence_count": self.source_occurrence_count,
            "request_occurrence_count": self.request_occurrence_count,
            "origin": self.origin,
        }
        payload.update(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EmissionRecord":
        known = {
            "unit_id", "mention_id", "entity_group_id", "action", "visible_to_cloud",
            "source_span", "request_span", "raw_content", "transformed_content",
            "emitted_text", "emission_status", "emission_reason", "semantic_category",
            "overlap_component_id", "suppressed_by_unit_id", "merged_into_unit_id",
            "source_occurrence_count", "request_occurrence_count", "origin", "metadata",
        }
        source_span = payload.get("source_span")
        request_span = payload.get("request_span")
        metadata = dict(payload.get("metadata") or {})
        metadata.update({key: value for key, value in payload.items() if key not in known})
        unit_id = str(payload.get("unit_id", ""))
        return cls(
            unit_id=unit_id,
            mention_id=str(payload.get("mention_id") or unit_id),
            entity_group_id=str(payload.get("entity_group_id") or unit_id),
            action=normalize_action(payload.get("action")),
            visible_to_cloud=bool(payload.get("visible_to_cloud")),
            source_span=tuple(map(int, source_span)) if source_span is not None else None,
            request_span=tuple(map(int, request_span)) if request_span is not None else None,
            raw_content=str(payload.get("raw_content") or ""),
            transformed_content=payload.get("transformed_content"),
            emitted_text=payload.get("emitted_text"),
            emission_status=str(payload.get("emission_status") or ""),
            emission_reason=str(payload.get("emission_reason") or ""),
            semantic_category=str(payload.get("semantic_category") or "unknown"),
            overlap_component_id=payload.get("overlap_component_id"),
            suppressed_by_unit_id=payload.get("suppressed_by_unit_id"),
            merged_into_unit_id=payload.get("merged_into_unit_id"),
            source_occurrence_count=int(payload.get("source_occurrence_count") or 0),
            request_occurrence_count=int(payload.get("request_occurrence_count") or 0),
            origin=str(payload.get("origin") or "source_prompt"),
            metadata=metadata,
        )

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


@dataclass(frozen=True)
class RequestValidationResult(Mapping[str, Any]):
    valid: bool
    hard_failures: tuple[dict[str, Any], ...]
    warnings: tuple[dict[str, Any], ...]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "hard_failures": [dict(item) for item in self.hard_failures],
            "warnings": [dict(item) for item in self.warnings],
            "summary": dict(self.summary),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


@dataclass(frozen=True)
class CloudRequestArtifact:
    request_text: str
    request_hash: str
    request_mode: str
    emission_manifest: tuple[EmissionRecord, ...]
    validation: RequestValidationResult
    warnings: tuple[str, ...] = ()
    overlap_summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected = hashlib.sha256(self.request_text.encode("utf-8")).hexdigest()
        if self.request_hash != expected:
            raise ValueError("CloudRequestArtifact request_hash does not match request_text")

    def __iter__(self):
        # Historical tuple-unpacking compatibility.
        yield self.request_text
        yield self.emission_manifest

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_text": self.request_text,
            "request_hash": self.request_hash,
            "request_mode": self.request_mode,
            "emission_manifest": [record.to_dict() for record in self.emission_manifest],
            "validation": self.validation.to_dict(),
            "warnings": list(self.warnings),
            "overlap_summary": dict(self.overlap_summary),
            "metadata": dict(self.metadata),
        }


# Deprecated name preserved as an identity alias, not a second result schema.
RequestBuildResult = CloudRequestArtifact


class RequestArtifactValidationError(RuntimeError):
    """Raised when a request artifact violates the cloud-boundary contract."""


def text_occurrence_spans(text: str, value: Any) -> list[tuple[int, int]]:
    needle = str(value or "")
    if not needle:
        return []
    if needle != needle.strip():
        pattern = re.escape(needle)
    elif needle.isascii() and re.search(r"[A-Za-z0-9]", needle):
        pattern = rf"(?<!\w){re.escape(needle)}(?!\w)"
    else:
        pattern = re.escape(needle)
    return [match.span() for match in re.finditer(pattern, text, re.IGNORECASE)]


def text_occurrence_count(text: str, value: Any) -> int:
    return len(text_occurrence_spans(text, value))


def _trusted_public_option_spans(
    record_list: list[dict[str, Any]],
    request_length: int,
) -> tuple[tuple[int, int], ...]:
    spans: set[tuple[int, int]] = set()
    for record in record_list:
        for value in record.get("trusted_public_option_spans") or ():
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                continue
            start, end = int(value[0]), int(value[1])
            if 0 <= start <= end <= request_length:
                spans.add((start, end))
    return tuple(sorted(spans))


def _occurrences_outside_trusted_spans(
    text: str,
    value: Any,
    trusted_spans: tuple[tuple[int, int], ...],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    occurrences = text_occurrence_spans(text, value)
    trusted: list[tuple[int, int]] = []
    untrusted: list[tuple[int, int]] = []
    for occurrence in occurrences:
        target = trusted if any(
            start <= occurrence[0] and occurrence[1] <= end
            for start, end in trusted_spans
        ) else untrusted
        target.append(occurrence)
    return trusted, untrusted


def _record_dict(record: EmissionRecord | Mapping[str, Any]) -> dict[str, Any]:
    return record.to_dict() if isinstance(record, EmissionRecord) else dict(record)


def validate_request_emission_consistency(
    allocation_policy: Any,
    cloud_request: str,
    emission_manifest: tuple[EmissionRecord, ...] | list[EmissionRecord | Mapping[str, Any]],
) -> RequestValidationResult:
    allocation = allocation_policy.to_dict() if hasattr(allocation_policy, "to_dict") else allocation_policy
    units = allocation.get("allocated_units", allocation if isinstance(allocation, list) else [])
    record_list = [_record_dict(record) for record in emission_manifest]
    trusted_option_spans = _trusted_public_option_spans(record_list, len(cloud_request))
    hard_failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    unit_ids = [str(unit.get("unit_id", unit.get("id", ""))) for unit in units]
    record_ids = [str(record.get("unit_id", "")) for record in record_list]
    for duplicate_id in sorted({item for item in record_ids if record_ids.count(item) > 1}):
        hard_failures.append({"code": "duplicate_manifest_record", "unit_id": duplicate_id})
    records = {str(record.get("unit_id")): record for record in record_list}
    for extra_id in sorted(set(record_ids) - set(unit_ids)):
        hard_failures.append({"code": "unknown_manifest_unit", "unit_id": extra_id})
    counts = {
        "total_mentions": len(units), "emitted_mentions": 0, "local_hidden_mentions": 0,
        "merged_mentions": 0, "suppressed_mentions": 0,
        "unexplained_visible_omissions": 0, "unexplained_disclose_omissions": 0,
        "invalid_span_omissions": 0, "unresolved_crossing_overlap_omissions": 0,
        "request_builder_errors": 0,
        "trusted_public_option_spans": len(trusted_option_spans),
        "local_raw_trusted_option_collisions": 0,
        "request_sha256": hashlib.sha256(cloud_request.encode("utf-8")).hexdigest(),
    }
    for unit in units:
        unit_id = str(unit.get("unit_id", unit.get("id", "")))
        action = normalize_action(unit.get("action")).value
        visible = bool(unit.get("visible_to_cloud")) and action != "local"
        record = records.get(unit_id)
        if record is None:
            hard_failures.append({"code": "missing_manifest_record", "unit_id": unit_id})
            counts["request_builder_errors"] += 1
            continue
        status = str(record.get("emission_status", ""))
        if normalize_action(record.get("action", action)) is not normalize_action(action):
            hard_failures.append({"code": "manifest_action_mismatch", "unit_id": unit_id, "status": status})
        if action == "local" and (record.get("visible_to_cloud") or status in EMITTED_STATUSES):
            hard_failures.append({"code": "local_marked_as_emitted", "unit_id": unit_id, "status": status})
        if status in EMITTED_STATUSES:
            counts["emitted_mentions"] += 1
        if status == "local_hidden":
            counts["local_hidden_mentions"] += 1
        if "merged" in status or "equivalent" in status:
            counts["merged_mentions"] += 1
        if status.startswith("suppressed"):
            counts["suppressed_mentions"] += 1
        if status == "omitted_invalid_span":
            counts["invalid_span_omissions"] += 1
        if status == "omitted_unresolved_crossing_overlap":
            counts["unresolved_crossing_overlap_omissions"] += 1
            hard_failures.append({"code": "unresolved_crossing_overlap", "unit_id": unit_id, "status": status})
        if status == "omitted_request_builder_error":
            counts["request_builder_errors"] += 1
            hard_failures.append({"code": "request_builder_error", "unit_id": unit_id, "status": status})

        representative_id = record.get("merged_into_unit_id") or record.get("suppressed_by_unit_id")
        if status.startswith("suppressed") or "merged" in status or "equivalent" in status:
            if not representative_id or str(representative_id) not in records:
                hard_failures.append({"code": "invalid_representative_reference", "unit_id": unit_id, "status": status})
        if status in EMITTED_STATUSES:
            span = record.get("request_span")
            emitted = record.get("emitted_text")
            if not span or len(span) != 2:
                hard_failures.append({"code": "emitted_without_request_span", "unit_id": unit_id, "status": status})
            elif not (0 <= int(span[0]) <= int(span[1]) <= len(cloud_request)):
                hard_failures.append({"code": "invalid_request_span", "unit_id": unit_id, "status": status})
            elif emitted is not None and cloud_request[int(span[0]):int(span[1])] != str(emitted):
                hard_failures.append({"code": "request_span_text_mismatch", "unit_id": unit_id, "status": status})

        trusted_raw, untrusted_raw = _occurrences_outside_trusted_spans(
            cloud_request, unit.get("raw_content"), trusted_option_spans,
        )
        _, untrusted_transformed = _occurrences_outside_trusted_spans(
            cloud_request, unit.get("transformed_content"), trusted_option_spans,
        )
        raw_found = bool(untrusted_raw)
        transformed_found = bool(untrusted_transformed)
        request_span = record.get("request_span") or []
        raw_content = str(unit.get("raw_content") or "")
        exact_raw_at_emission_span = bool(
            raw_content
            and len(request_span) == 2
            and 0 <= int(request_span[0]) <= int(request_span[1]) <= len(cloud_request)
            and cloud_request[int(request_span[0]):int(request_span[1])] == raw_content
            and str(record.get("emitted_text") or "") == raw_content
        )
        if not visible and raw_found:
            hard_failures.append({"code": "local_raw_leak", "unit_id": unit_id, "status": status})
        elif not visible and trusted_raw:
            counts["local_raw_trusted_option_collisions"] += len(trusted_raw)
            warnings.append({
                "code": "local_raw_collision_in_trusted_public_option",
                "unit_id": unit_id,
                "status": status,
                "occurrence_count": len(trusted_raw),
            })
        if action == "disclose" and visible:
            broad_container = str(unit.get("semantic_category") or "") in {
                "background", "constraint", "content", "fact_pattern", "legal_reasoning",
                "legal_rule", "party_argument", "preference", "prompt_content",
                "prompt_context", "task_goal",
            }
            explained = (
                status in EMITTED_STATUSES
                and (raw_found or exact_raw_at_emission_span)
            ) or (
                broad_container and status in {"suppressed_by_overlap_resolution", "suppressed_by_parent"}
            )
            if not explained:
                counts["unexplained_disclose_omissions"] += 1
                hard_failures.append({"code": "unexplained_disclose_omission", "unit_id": unit_id, "status": status})
        elif action in {"abstract", "obfuscate"} and visible:
            explained = (status in EMITTED_STATUSES and transformed_found) or status in VISIBLE_EXPLAINED_STATUSES
            if not explained:
                counts["unexplained_visible_omissions"] += 1
                hard_failures.append({"code": "unexplained_visible_omission", "unit_id": unit_id, "status": status})
    return RequestValidationResult(
        valid=not hard_failures,
        hard_failures=tuple(hard_failures),
        warnings=tuple(warnings),
        summary=counts,
    )


def validate_cloud_boundary_consistency(
    allocation_policy: Any,
    cloud_observation: Any,
    cloud_request: str,
    emission_manifest: tuple[EmissionRecord, ...] | list[EmissionRecord | Mapping[str, Any]],
) -> RequestValidationResult:
    """Fail closed when local-only content crosses a sendable boundary field."""

    allocation = allocation_policy.to_dict() if hasattr(allocation_policy, "to_dict") else allocation_policy
    observation = cloud_observation.to_dict() if hasattr(cloud_observation, "to_dict") else cloud_observation
    consistency = validate_request_emission_consistency(allocation, cloud_request, emission_manifest)
    units = allocation.get("allocated_units", allocation if isinstance(allocation, list) else [])
    observation_payload = dict(observation or {})
    # The manifest is an internal audit object and intentionally contains raw
    # values. It is never the payload sent to the cloud.
    observation_payload.pop("emission_manifest", None)
    failures = list(consistency.hard_failures)
    expected_hash = hashlib.sha256(cloud_request.encode("utf-8")).hexdigest()
    if observation_payload.get("request_text") not in (None, cloud_request):
        failures.append({"code": "cloud_observation_request_mismatch"})
    if observation_payload.get("request_hash") not in (None, expected_hash):
        failures.append({"code": "cloud_observation_hash_mismatch"})
    # request_text has already passed provenance-aware request validation.
    # Exclude that duplicate field while checking the remaining observation
    # metadata and visible representations for local-only values.
    observation_payload.pop("request_text", None)
    observation_text = json.dumps(observation_payload, ensure_ascii=False, sort_keys=True)
    for unit in units:
        action = normalize_action(unit.get("action"))
        if action is InformationAction.LOCAL and text_occurrence_count(observation_text, unit.get("raw_content")) > 0:
            failures.append({
                "code": "local_raw_leak_in_cloud_observation",
                "unit_id": str(unit.get("unit_id", unit.get("id", ""))),
            })
    deduplicated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for failure in failures:
        key = json.dumps(failure, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            deduplicated.append(failure)
    summary = dict(consistency.summary)
    summary.update({"boundary_version": "te_msi_cloud_boundary_v2"})
    return RequestValidationResult(
        valid=not deduplicated,
        hard_failures=tuple(deduplicated),
        warnings=consistency.warnings,
        summary=summary,
    )


def enforce_cloud_boundary_consistency(
    allocation_policy: Any,
    cloud_observation: Any,
    cloud_request: str,
    emission_manifest: tuple[EmissionRecord, ...] | list[EmissionRecord | Mapping[str, Any]],
) -> RequestValidationResult:
    report = validate_cloud_boundary_consistency(
        allocation_policy, cloud_observation, cloud_request, emission_manifest,
    )
    if not report.valid:
        safe = [
            {key: item.get(key) for key in ("code", "unit_id", "status") if item.get(key) is not None}
            for item in report.hard_failures
        ]
        raise RequestArtifactValidationError(f"Cloud boundary consistency failure: {safe}")
    return report
