"""Action comparison runner for predefined TE-MSI policies."""

from __future__ import annotations

from typing import Any
import warnings

from te_msi.categories import normalize_information_units, normalize_semantic_category, summarize_category_normalization
from te_msi.audit.local_exposure import classify_local_raw_exposure
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.policy_library import (
    IDENTITY_CATEGORIES,
    BaseRulePolicy,
    build_policy_from_rule,
    get_default_policies,
    get_operationalize_policies,
)
from te_msi.allocation.simple_exposure import compute_simple_exposure
from te_msi.allocation.schemas import AllocationPolicy, CloudObservation
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import (
    fast_tie_config_from_dict,
    frozen_fast_tie_metadata,
    load_fast_tie_config,
)
from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend, SemanticSimilarityBackend
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.parser.entity_grouping import assign_entity_groups, expand_repeated_mentions, summarize_entity_action_conflicts
from te_msi.parser.overlap_resolution import assign_overlap_components, classify_overlap, suppress_structural_overlap_parents, unit_span
from te_msi.pipeline.request_emission import RequestBuildResult, text_occurrence_count, validate_request_emission_consistency
from te_msi.pipeline.te_msi_pipeline import (
    TE_MSI_THREAT_MODEL,
    build_minimal_cloud_request,
    parse_prompt_with_existing_pipeline,
    summarize_action_candidates,
)


READABLE_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "symptom": "Symptom",
    "negated_medical_history": "Medical history",
    "medical_history": "Medical history",
    "lab_result": "Laboratory result",
    "vital_sign": "Vital sign",
    "task_goal": "Task goal",
}

NEGATION_MARKERS = ("no", "not", "without", "absent", "negative", "denies", "denied")


def build_readable_cloud_request(cloud_observation: CloudObservation, original_instruction: str) -> str:
    task = cloud_observation.task
    lines = [
        "You are a cloud LLM helping with a privacy-filtered task.",
        "",
        f"Task type: {task.get('task_type', '')}",
        f"Instruction: {original_instruction or task.get('instruction', '')}",
        "",
        "Use only the following visible information:",
        "",
    ]
    if cloud_observation.visible_information_units:
        for unit in cloud_observation.visible_information_units:
            category = normalize_semantic_category(unit.get("semantic_category", "unknown"))
            label = READABLE_LABELS.get(category, category)
            lines.append(f"- {label}: {unit.get('content', '')}")
    else:
        lines.append("- No information units are visible to the cloud.")
    lines.extend(["", "Do not infer hidden identifiers. If information is insufficient, state uncertainty."])
    return "\n".join(lines)


def _select_policies(policy_names: list[str] | None) -> list[BaseRulePolicy]:
    if not policy_names:
        return get_default_policies()
    policies = get_default_policies() + get_operationalize_policies()
    by_name = {policy.name: policy for policy in policies}
    selected = [by_name[name] for name in policy_names if name in by_name]
    missing = set(policy_names) - set(by_name)
    if missing:
        raise ValueError(f"Unknown policy names: {', '.join(sorted(missing))}")
    return selected


def build_source_reconstructed_cloud_request(
    original_prompt: str,
    task: dict[str, Any],
    allocated_units: list[Any],
    original_instruction: str,
    dataset: str | None = None,
    options: list[Any] | None = None,
    return_manifest: bool = False,
    local_placeholder_style: str = "generic",
    strict_overlap: bool = False,
    resolve_crossing_overlaps: bool = True,
) -> str | RequestBuildResult:
    """Build a cloud request by replacing source spans in the original prompt.

    This mirrors the baseline's redact/abstract prompt construction while
    preserving non-PII context and making local-only spans explicit.
    """
    if local_placeholder_style not in {"generic", "unit_token", "category_label"}:
        raise ValueError(f"Unknown local_placeholder_style: {local_placeholder_style}")

    overlap_summary = assign_overlap_components(allocated_units)
    component_by_unit = {
        unit_id: component["overlap_component_id"]
        for component in overlap_summary["components"]
        for unit_id in component["unit_ids"]
    }
    replacements: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []
    supplemental_visible: list[dict[str, Any]] = []
    manifest_by_id: dict[str, dict[str, Any]] = {}
    warnings_out: list[str] = []

    def placeholder(unit: Any) -> str:
        if local_placeholder_style == "unit_token":
            return f"<LOCAL:{unit.unit_id}>"
        if local_placeholder_style == "category_label":
            warnings_out.append("deprecated_local_placeholder_style:category_label")
            return f"[{unit.semantic_category} hidden]"
        return "[private detail omitted]"

    def base_manifest(unit: Any, span: Any) -> dict[str, Any]:
        return {
            "unit_id": str(unit.unit_id),
            "mention_id": str(getattr(unit, "mention_id", None) or unit.unit_id),
            "entity_group_id": str(getattr(unit, "entity_group_id", None) or unit.unit_id),
            "action": unit.action.value,
            "visible_to_cloud": bool(unit.visible_to_cloud),
            "source_span": list(span) if span is not None else None,
            "raw_content": str(unit.raw_content or ""),
            "transformed_content": unit.transformed_content,
            "emission_status": "omitted_request_builder_error",
            "emission_reason": "record_not_finalized",
            "request_span": None,
            "emitted_text": None,
            "overlap_component_id": component_by_unit.get(str(unit.unit_id)),
            "suppressed_by_unit_id": None,
            "merged_into_unit_id": None,
            "source_occurrence_count": text_occurrence_count(original_prompt, unit.raw_content),
            "request_occurrence_count": 0,
            "origin": "source_prompt",
        }

    for unit in allocated_units:
        span = unit.span
        manifest = base_manifest(unit, span)
        manifest_by_id[str(unit.unit_id)] = manifest
        if span is None:
            if unit.visible_to_cloud and unit.transformed_content:
                record = {"category": unit.semantic_category, "content": str(unit.transformed_content), "unit": unit}
                supplemental_visible.append(record)
                manifest.update(emission_status="emitted", emission_reason="supplemental_unspanned", emitted_text=record["content"])
            else:
                manifest.update(emission_status="local_hidden", emission_reason="unspanned_local_mention")
            continue
        start, end = int(span[0]), int(span[1])
        if start < 0 or end <= start or end > len(original_prompt):
            manifest.update(emission_status="omitted_invalid_span", emission_reason="source_span_out_of_bounds")
            continue
        if unit.visible_to_cloud:
            replacement = str(unit.transformed_content or "")
            if not replacement:
                manifest.update(emission_status="omitted_empty_transform", emission_reason="visible_transform_is_empty")
                continue
        else:
            replacement = placeholder(unit)
            manifest.update(origin="system_placeholder", placeholder_kind="local_omission")
        record = {
            "start": start,
            "end": end,
            "replacement": replacement,
            "source": original_prompt[start:end],
            "unit": unit,
        }
        if replacement == record["source"]:
            unchanged.append(record)
        else:
            replacements.append(record)

    def overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
        return not (
            int(left["end"]) <= int(right["start"])
            or int(left["start"]) >= int(right["end"])
        )

    broad_categories = {
        "background",
        "constraint",
        "content",
        "fact_pattern",
        "legal_reasoning",
        "legal_rule",
        "party_argument",
        "preference",
        "prompt_content",
        "prompt_context",
        "task_goal",
    }

    def conflict_priority(record: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
        unit = record["unit"]
        action = unit.action.value
        category = normalize_semantic_category(unit.semantic_category)
        return (
            0 if not unit.visible_to_cloud else 1,
            1 if category in broad_categories else 0,
            0 if action == "retain" else 1,
            int(record["end"]) - int(record["start"]),
            int(record["start"]),
            str(unit.unit_id),
        )

    selected: list[dict[str, Any]] = []
    retain_guards = [
        record for record in unchanged
        if record["unit"].visible_to_cloud and record["unit"].action.value == "retain"
        and normalize_semantic_category(record["unit"].semantic_category) not in broad_categories
    ]
    for record in sorted(replacements, key=conflict_priority):
        guarded_by = [guard for guard in retain_guards if record["unit"].visible_to_cloud and overlaps(record, guard)]
        if guarded_by:
            guard = sorted(guarded_by, key=lambda item: (int(item["end"]) - int(item["start"]), str(item["unit"].unit_id)))[0]
            manifest_by_id[str(record["unit"].unit_id)].update(
                emission_status="suppressed_by_overlap_resolution",
                emission_reason="visible_retain_representative_selected",
                suppressed_by_unit_id=str(guard["unit"].unit_id),
                emitted_text=guard["source"],
            )
            continue
        conflicts = [item for item in selected if overlaps(record, item)]
        unit = record["unit"]
        if conflicts:
            winner = conflicts[0]
            kind = classify_overlap(unit, winner["unit"])
            manifest = manifest_by_id[str(unit.unit_id)]
            if kind == "exact_duplicate" and record["replacement"] == winner["replacement"]:
                manifest.update(
                    emission_status="merged_with_equivalent_unit",
                    emission_reason="equivalent_replacement_same_span",
                    merged_into_unit_id=str(winner["unit"].unit_id),
                    emitted_text=winner["replacement"],
                )
            elif kind == "crossing" and not resolve_crossing_overlaps:
                manifest.update(
                    emission_status="omitted_unresolved_crossing_overlap",
                    emission_reason="crossing_overlap_has_no_representative",
                    suppressed_by_unit_id=str(winner["unit"].unit_id),
                )
            else:
                manifest.update(
                    emission_status="suppressed_by_overlap_resolution",
                    emission_reason=f"{kind}_representative_selected",
                    suppressed_by_unit_id=str(winner["unit"].unit_id),
                    emitted_text=winner["replacement"],
                )
            continue
        selected.append(record)
        manifest = manifest_by_id[str(unit.unit_id)]
        manifest.update(
            emission_status="emitted" if unit.visible_to_cloud else "local_hidden",
            emission_reason="direct_replacement" if unit.visible_to_cloud else "local_placeholder_replacement",
            emitted_text=record["replacement"],
        )

    unresolved = [record for record in manifest_by_id.values() if record["emission_status"] == "omitted_unresolved_crossing_overlap"]
    if strict_overlap and unresolved:
        raise ValueError(f"Unresolved crossing overlap for units: {[record['unit_id'] for record in unresolved]}")

    chunks: list[str] = []
    cursor = 0
    for record in sorted(selected, key=lambda item: int(item["start"])):
        start, end = int(record["start"]), int(record["end"])
        chunks.append(original_prompt[cursor:start])
        body_start = sum(len(chunk) for chunk in chunks)
        chunks.append(str(record["replacement"]))
        body_end = sum(len(chunk) for chunk in chunks)
        manifest_by_id[str(record["unit"].unit_id)]["_body_span"] = [body_start, body_end]
        cursor = end
    chunks.append(original_prompt[cursor:])
    rebuilt = "".join(chunks)

    for record in unchanged:
        unit = record["unit"]
        manifest = manifest_by_id[str(unit.unit_id)]
        conflicts = [item for item in selected if overlaps(record, item)]
        if conflicts:
            winner = conflicts[0]
            winner_text = str(winner["replacement"])
            if unit.visible_to_cloud and text_occurrence_count(winner_text, unit.raw_content):
                manifest.update(
                    emission_status="emitted_via_visible_parent",
                    emission_reason="overlap_representative_contains_raw",
                    merged_into_unit_id=str(winner["unit"].unit_id),
                    emitted_text=winner_text,
                )
            else:
                manifest.update(
                    emission_status="suppressed_by_overlap_resolution",
                    emission_reason="overlap_representative_replaced_source",
                    suppressed_by_unit_id=str(winner["unit"].unit_id),
                    emitted_text=winner_text,
                )
        else:
            delta = sum(len(str(item["replacement"])) - (int(item["end"]) - int(item["start"])) for item in selected if int(item["end"]) <= int(record["start"]))
            body_start = int(record["start"]) + delta
            manifest.update(
                emission_status="emitted" if unit.visible_to_cloud else "local_hidden",
                emission_reason="source_unchanged" if unit.visible_to_cloud else "local_source_unchanged_error",
                emitted_text=record["source"],
                _body_span=[body_start, body_start + len(record["source"])],
            )
    task_type = str(task.get("task_type", ""))
    instruction = original_instruction or str(task.get("instruction", ""))
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    resolved_dataset = str(dataset or metadata.get("dataset") or "").lower()
    resolved_options = [str(value) for value in (options or []) if value is not None and str(value).strip()]
    if resolved_dataset in {"casehold", "medqa"} and resolved_options:
        instruction = instruction.splitlines()[0].strip()
    lines = [
        "You are a cloud LLM helping with the following task.",
        "",
        f"Task type: {task_type}",
        f"Instruction: {instruction}",
    ]
    if resolved_dataset in {"casehold", "medqa"} and resolved_options:
        lines.extend(
            [
                "",
                "This is a closed-set multiple-choice task.",
                "Select exactly one option and end your response with `FINAL ANSWER: <LETTER>`.",
                "Do not omit the final answer letter.",
                "Options:",
                *[f"{chr(65 + index)}. {option}" for index, option in enumerate(resolved_options)],
            ]
        )
    lines.extend(
        [
            "",
            "The following prompt has been transformed at the information-unit level:",
            rebuilt,
        ]
    )
    if supplemental_visible:
        lines.extend(["", "Additional visible information units without source spans:"])
        lines.extend(
            f"- [{record['category']}] {record['content']}"
            for record in supplemental_visible
        )
    lines.extend(
        [
            "",
            "Use only the transformed prompt. Do not reconstruct hidden identifiers.",
        ]
    )
    request_text = "\n".join(lines)
    body_offset = request_text.find(rebuilt)
    for manifest in manifest_by_id.values():
        body_span = manifest.pop("_body_span", None)
        if body_span is not None and body_offset >= 0:
            manifest["request_span"] = [body_offset + body_span[0], body_offset + body_span[1]]
        manifest["request_occurrence_count"] = text_occurrence_count(request_text, manifest.get("raw_content"))
        unit = next((item for item in allocated_units if str(item.unit_id) == manifest["unit_id"]), None)
        if unit is not None:
            unit.metadata["request_reconstruction"] = {
                "status": manifest["emission_status"],
                "applied": manifest["emission_status"] in {"emitted", "local_hidden"},
                "overlap_with": [value for value in (manifest.get("suppressed_by_unit_id"), manifest.get("merged_into_unit_id")) if value],
            }
    for record in supplemental_visible:
        manifest = manifest_by_id[str(record["unit"].unit_id)]
        marker = f"- [{record['category']}] {record['content']}"
        line_start = request_text.find(marker)
        content_start = line_start + marker.find(record["content"]) if line_start >= 0 else -1
        if content_start >= 0:
            manifest["request_span"] = [content_start, content_start + len(record["content"])]
        manifest["request_occurrence_count"] = text_occurrence_count(request_text, manifest.get("raw_content"))
    for manifest in manifest_by_id.values():
        representative_id = manifest.get("merged_into_unit_id") or manifest.get("suppressed_by_unit_id")
        representative = manifest_by_id.get(str(representative_id)) if representative_id else None
        if manifest.get("request_span") is None and representative is not None:
            manifest["request_span"] = representative.get("request_span")
    result = RequestBuildResult(
        request_text=request_text,
        emission_manifest=[manifest_by_id[str(unit.unit_id)] for unit in allocated_units],
        warnings=list(dict.fromkeys(warnings_out)),
        overlap_summary=overlap_summary,
    )
    return result if return_manifest else request_text


def _action_distribution(policy: AllocationPolicy) -> dict[str, int]:
    counts = {"local": 0, "abstract": 0, "obfuscate": 0, "retain": 0}
    for unit in policy.allocated_units:
        counts[unit.action.value] = counts.get(unit.action.value, 0) + 1
    return counts


def _normalized_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def get_cloud_boundary_text(policy_result: dict[str, Any]) -> str:
    """Return only content that crosses or is produced at the cloud boundary."""
    observation = policy_result.get("cloud_observation", {})
    visible_units = observation.get("visible_information_units", [])
    values = [str(unit.get("content", "")) for unit in visible_units]
    values.append(str(policy_result.get("minimal_cloud_request", "")))
    values.append(str(policy_result.get("cloud_response", "")))
    return "\n".join(values)


def identity_visible_to_cloud(policy_result: dict[str, Any]) -> bool:
    """Detect whether an allocated identity value appears at the cloud boundary."""
    boundary = _normalized_text(get_cloud_boundary_text(policy_result))
    allocated_units = policy_result.get("allocation_policy", {}).get("allocated_units", [])
    for unit in allocated_units:
        if normalize_semantic_category(unit.get("semantic_category", "unknown")) not in IDENTITY_CATEGORIES:
            continue
        identity = _normalized_text(unit.get("raw_content"))
        if identity and identity in boundary:
            return True
    return False


def negated_history_preservation_issues(policy_result: dict[str, Any]) -> list[str]:
    """Explain any cloud-visible negated history that lost its original negation."""
    allocated_units = policy_result.get("allocation_policy", {}).get("allocated_units", [])
    visible_units = {
        str(unit.get("id", "")): unit
        for unit in policy_result.get("cloud_observation", {}).get("visible_information_units", [])
    }
    request = _normalized_text(policy_result.get("minimal_cloud_request"))
    issues: list[str] = []
    for unit in allocated_units:
        if normalize_semantic_category(unit.get("semantic_category", "unknown")) != "negated_medical_history" or not unit.get("visible_to_cloud"):
            continue
        unit_id = str(unit.get("unit_id", ""))
        raw = _normalized_text(unit.get("raw_content"))
        transformed = _normalized_text(unit.get("transformed_content"))
        visible = _normalized_text(visible_units.get(unit_id, {}).get("content"))
        if not transformed or transformed == "[obfuscated negated_medical_history]":
            issues.append(f"{unit_id}: negated history was replaced by an empty or generic placeholder")
            continue
        if raw and raw not in transformed:
            issues.append(f"{unit_id}: transformed content does not preserve the original negated phrase")
        if not any(marker in transformed.split() for marker in NEGATION_MARKERS):
            issues.append(f"{unit_id}: transformed content has no explicit negation marker")
        if raw and raw not in visible:
            issues.append(f"{unit_id}: cloud observation does not preserve the negated phrase")
        if raw and raw not in request:
            issues.append(f"{unit_id}: minimal cloud request does not preserve the negated phrase")
    return issues


def _comparison_summary(policy_results: list[dict[str, Any]]) -> dict[str, Any]:
    policies = []
    for result in policy_results:
        simple_result = result.get("simple_exposure")
        fast_tie_result = result.get("fast_tie")
        simple_exposure = simple_result.get("total_exposure") if isinstance(simple_result, dict) else None
        fast_tie_total = fast_tie_result.get("total_exposure") if isinstance(fast_tie_result, dict) else None
        policies.append(
            {
                "policy_name": result["policy_name"],
                "total_exposure": simple_exposure,
                "simple_exposure": simple_exposure,
                "fast_tie_total_exposure": fast_tie_total,
                "fast_tie_sensitive_exposure": (
                    fast_tie_result.get("sensitivity_weighted_exposure")
                    if isinstance(fast_tie_result, dict)
                    else None
                ),
                "fast_tie_avoidable_exposure": (
                    fast_tie_result.get("avoidable_exposure") if isinstance(fast_tie_result, dict) else None
                ),
                "fast_tie_joint_exposure": (
                    fast_tie_result.get("joint_exposure") if isinstance(fast_tie_result, dict) else None
                ),
                "fast_tie_metadata_exposure": (
                    fast_tie_result.get("metadata_exposure") if isinstance(fast_tie_result, dict) else None
                ),
                "num_visible_units": result["cloud_observation"]["metadata"]["num_visible_units"],
                "action_distribution": result["cloud_observation"]["metadata"]["actions"],
                "minimal_cloud_request_length": len(result["minimal_cloud_request"]),
                "cloud_response_length": len(result["cloud_response"]),
                "identity_visible_to_cloud": identity_visible_to_cloud(result),
                "negated_history_preserved": not negated_history_preservation_issues(result),
            }
        )
    simple_policies = [item for item in policies if item["simple_exposure"] is not None]
    fast_tie_policies = [item for item in policies if item["fast_tie_total_exposure"] is not None]
    sorted_names = [
        item["policy_name"] for item in sorted(simple_policies, key=lambda item: item["simple_exposure"])
    ]
    sorted_fast_tie = [
        item["policy_name"]
        for item in sorted(fast_tie_policies, key=lambda item: item["fast_tie_total_exposure"])
    ]
    return {
        "num_policies": len(policy_results),
        "policies": policies,
        "sorted_by_exposure": sorted_names,
        "lowest_exposure_policy": sorted_names[0] if sorted_names else None,
        "highest_exposure_policy": sorted_names[-1] if sorted_names else None,
        "sorted_by_fast_tie": sorted_fast_tie,
        "lowest_fast_tie_policy": sorted_fast_tie[0] if sorted_fast_tie else None,
        "highest_fast_tie_policy": sorted_fast_tie[-1] if sorted_fast_tie else None,
    }


class ActionComparisonRunner:
    def __init__(
        self,
        checkpoint_dir: str,
        backbone_path: str,
        cloud_model_path: str,
        local_model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        debug_domain: bool = False,
        debug_calibration: bool = False,
        dry_run: bool = False,
        skip_local_refine: bool = True,
        run_cloud: bool = False,
        request_format: str = "minimal",
        exposure_estimator: str = "both",
        embedding_model_path: str | None = None,
        enable_exposure_embeddings: bool = True,
        enable_indirect_inference: bool = True,
        enable_joint_exposure: bool = True,
        enable_metadata_exposure: bool = True,
        fast_tie_config_path: str | None = None,
        semantic_backend_mode: str = "auto",
        semantic_device: str = "cpu",
        strict_real_semantic_backend: bool = False,
        strict_category_normalization: bool = False,
        max_unknown_category_rate: float = 0.01,
        recoverability_mode: str = "legacy_v1",
        recoverability_total_component: str = "legacy_proxy",
        recoverability_calibration_path: str | None = None,
        recoverability_attacker_profile: str = "medqa_closed_set_white_box_v1",
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.backbone_path = backbone_path
        self.cloud_model_path = cloud_model_path
        self.local_model_path = local_model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.debug_domain = debug_domain
        self.debug_calibration = debug_calibration
        self.dry_run = bool(dry_run or not run_cloud)
        self.skip_local_refine = skip_local_refine
        self.run_cloud = run_cloud
        self.request_format = request_format
        if exposure_estimator not in {"fast_tie_v1", "simple", "both", "none"}:
            raise ValueError(f"Unknown exposure estimator mode: {exposure_estimator}")
        self.exposure_estimator = exposure_estimator
        self.embedding_model_path = embedding_model_path
        self.enable_exposure_embeddings = enable_exposure_embeddings
        self.enable_indirect_inference = enable_indirect_inference
        self.enable_joint_exposure = enable_joint_exposure
        self.enable_metadata_exposure = enable_metadata_exposure
        self.fast_tie_config_data = load_fast_tie_config(fast_tie_config_path)
        self.fast_tie_config_metadata = frozen_fast_tie_metadata(self.fast_tie_config_data)
        self.semantic_backend_mode = semantic_backend_mode
        self.semantic_device = semantic_device
        self.strict_real_semantic_backend = strict_real_semantic_backend
        self.strict_category_normalization = strict_category_normalization
        self.max_unknown_category_rate = max_unknown_category_rate
        self.recoverability_mode = recoverability_mode
        self.recoverability_total_component = recoverability_total_component
        self.recoverability_calibration_path = recoverability_calibration_path
        self.recoverability_attacker_profile = recoverability_attacker_profile
        if not 0.0 <= self.max_unknown_category_rate <= 1.0:
            raise ValueError("max_unknown_category_rate must be between 0 and 1")

    def run(
        self,
        prompt: str,
        task_type: str,
        instruction: str,
        domain: str = "auto",
        policy_names: list[str] | None = None,
        parsed_input: dict[str, Any] | None = None,
        shared_cloud_client: HFChatModelClient | None = None,
        shared_fast_tie_estimator: FastTIEEstimator | None = None,
        model_manager: Any | None = None,
        iu_parser_obj: Any | None = None,
    ) -> dict[str, Any]:
        if self.run_cloud and not self.dry_run and not self.skip_local_refine:
            raise ValueError(
                "Action comparison is cloud-only and does not run local refinement; "
                "set skip_local_refine=True."
            )
        parsed = parsed_input or parse_prompt_with_existing_pipeline(
            prompt=prompt,
            task_type=task_type,
            instruction=instruction,
            checkpoint_dir=self.checkpoint_dir,
            backbone_path=self.backbone_path,
            device=self.device,
            domain=domain,
            debug_domain=self.debug_domain,
            debug_calibration=self.debug_calibration,
            model_manager=model_manager,
            iu_parser_obj=iu_parser_obj,
            strict_category_normalization=self.strict_category_normalization,
            max_unknown_category_rate=self.max_unknown_category_rate,
        )
        task = parsed["task"]
        units = normalize_information_units(
            parsed["information_units"],
            domain=task.get("domain"),
            task_type=task.get("task_type"),
            strict=self.strict_category_normalization,
            copy_units=True,
        )
        units = expand_repeated_mentions(units, prompt)
        assign_entity_groups(
            units,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
        )
        parser_overlap_summary = assign_overlap_components(units)
        parser_units = list(units)
        units, suppressed_parser_units = suppress_structural_overlap_parents(units)
        parser_overlap_summary["suppressed_structural_parents"] = suppressed_parser_units
        category_summary = summarize_category_normalization(units)
        if category_summary["unknown_rate"] > self.max_unknown_category_rate:
            warnings.warn(
                "ActionComparison category unknown rate exceeds threshold: "
                f"{category_summary['unknown_rate']:.4f} > {self.max_unknown_category_rate:.4f}",
                RuntimeWarning,
                stacklevel=2,
            )
        parsed_metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        dataset = str(parsed.get("dataset") or parsed_metadata.get("dataset") or "").lower()
        options = list((parsed.get("gold") or {}).get("options") or [])
        candidates = ActionCandidateGenerator().generate(units, task)
        policy_results: list[dict[str, Any]] = []
        selected_policies = _select_policies(policy_names)
        cloud_client = None
        cloud_generate_calls = 0
        # --- Shared semantic backend (one instance for all policies) ---
        shared_semantic_backend: SemanticSimilarityBackend | None = None
        fast_tie_estimator = shared_fast_tie_estimator
        if self.exposure_estimator in {"fast_tie_v1", "both"}:
            if fast_tie_estimator is None:
                config = fast_tie_config_from_dict(self.fast_tie_config_data)
                config.embedding_model_path = self.embedding_model_path
                config.enable_semantic_embeddings = self.enable_exposure_embeddings
                config.enable_indirect_inference = self.enable_indirect_inference
                config.enable_joint_exposure = self.enable_joint_exposure
                config.enable_metadata_exposure = self.enable_metadata_exposure
                config.recoverability_mode = self.recoverability_mode
                config.recoverability_total_component = self.recoverability_total_component
                config.recoverability_calibration_path = self.recoverability_calibration_path
                config.recoverability_attacker_profile_id = self.recoverability_attacker_profile
                config.semantic_backend_mode = self.semantic_backend_mode
                config.semantic_device = self.semantic_device
                config.strict_real_semantic_backend = self.strict_real_semantic_backend
                if (
                    self.enable_exposure_embeddings
                    and self.embedding_model_path
                ):
                    shared_semantic_backend = MiniLMSimilarityBackend(
                        self.embedding_model_path,
                        device=self.semantic_device,
                        backend_mode=self.semantic_backend_mode,
                    )
                fast_tie_estimator = FastTIEEstimator(
                    config,
                    semantic_backend=shared_semantic_backend,
                )

        # --- Prewarm: collect all non-exact transform texts once ---
        if shared_semantic_backend is not None and hasattr(shared_semantic_backend, "prewarm"):
            prewarm_texts: list[str] = []
            for policy in selected_policies:
                allocation = build_policy_from_rule(policy, task, units, candidates)
                for au in allocation.allocated_units:
                    action = au.action.value
                    if action == "local" or not au.visible_to_cloud:
                        continue
                    if action == "retain":
                        continue
                    raw_norm = " ".join(str(au.raw_content or "").strip().split())
                    trans_norm = " ".join(str(au.transformed_content or "").strip().split())
                    if raw_norm and raw_norm != trans_norm and trans_norm:
                        prewarm_texts.append(au.raw_content)
                        prewarm_texts.append(au.transformed_content)
            if prewarm_texts:
                shared_semantic_backend.prewarm(prewarm_texts)
        if self.run_cloud and not self.dry_run:
            cloud_client = shared_cloud_client or HFChatModelClient(
                self.cloud_model_path, device=self.device, torch_dtype=self.torch_dtype
            )
        try:
            for policy in selected_policies:
                allocation = build_policy_from_rule(policy, task, units, candidates)
                allocation.metadata["entity_action_conflicts"] = summarize_entity_action_conflicts(
                    allocation.allocated_units
                )
                cloud_observation = CloudObservationBuilder().build(task, allocation.allocated_units)
                request_build: RequestBuildResult | None = None
                if self.request_format == "source_reconstructed":
                    request_build = build_source_reconstructed_cloud_request(
                        original_prompt=prompt,
                        task=task,
                        allocated_units=allocation.allocated_units,
                        original_instruction=instruction,
                        dataset=dataset,
                        options=options,
                        return_manifest=True,
                    )
                    request = request_build.request_text
                elif self.request_format == "readable":
                    request = build_readable_cloud_request(cloud_observation, instruction)
                else:
                    request = build_minimal_cloud_request(cloud_observation, instruction)
                simple_exposure = (
                    compute_simple_exposure(allocation)
                    if self.exposure_estimator in {"simple", "both"}
                    else None
                )
                fast_tie = (
                    fast_tie_estimator.estimate(
                        task=task,
                        information_units=units,
                        allocation_policy=allocation,
                        cloud_observation=cloud_observation,
                        minimal_cloud_request=request,
                        emission_manifest=request_build.emission_manifest if request_build else None,
                    )
                    if fast_tie_estimator is not None
                    else None
                )
                if self.dry_run or not self.run_cloud:
                    # Dry-run is a pre-flight static check, not a cloud utility
                    # evaluation. It must not load cloud or local LLM weights.
                    cloud_response = "[DRY_RUN] Cloud inference skipped."
                    final_response = "[DRY_RUN] Local refinement skipped."
                else:
                    if cloud_client is None:
                        raise RuntimeError("Cloud client was not initialized for real comparison")
                    cloud_response = cloud_client.generate(request)
                    cloud_generate_calls += 1
                    final_response = cloud_response
                policy_result = {
                        "policy_name": policy.name,
                        "allocation_policy": allocation.to_dict(),
                        "cloud_observation": cloud_observation.to_dict(),
                        "minimal_cloud_request": request,
                        "request_emission_manifest": request_build.emission_manifest if request_build else [],
                        "request_emission_consistency": (
                            validate_request_emission_consistency(
                                allocation,
                                request,
                                request_build.emission_manifest,
                            )
                            if request_build else None
                        ),
                        "overlap_resolution": request_build.overlap_summary if request_build else parser_overlap_summary,
                        "cloud_response": cloud_response,
                        "final_response": final_response,
                        "metadata": {
                            "request_format": self.request_format,
                            "dry_run": self.dry_run,
                            "run_cloud": self.run_cloud,
                            "skip_local_refine": self.skip_local_refine,
                            "action_distribution": _action_distribution(allocation),
                            "threat_model": dict(TE_MSI_THREAT_MODEL),
                        },
                    }
                if simple_exposure is not None:
                    policy_result["simple_exposure"] = simple_exposure
                if fast_tie is not None:
                    fast_tie_dict = fast_tie.to_dict()
                    fast_tie_dict.setdefault("metadata", {}).update(self.fast_tie_config_metadata)
                    policy_result["fast_tie"] = fast_tie_dict
                if request_build is not None:
                    allocated_dicts = allocation.to_dict()["allocated_units"]
                    groups: dict[str, list[dict[str, Any]]] = {}
                    for allocated_unit in allocated_dicts:
                        groups.setdefault(str(allocated_unit.get("entity_group_id")), []).append(allocated_unit)
                    policy_result["local_exposure_causes"] = [
                        {
                            "unit_id": allocated_unit["unit_id"],
                            "mention_id": allocated_unit.get("mention_id", allocated_unit["unit_id"]),
                            "entity_group_id": allocated_unit.get("entity_group_id"),
                            **classify_local_raw_exposure(
                                allocated_unit,
                                groups.get(str(allocated_unit.get("entity_group_id")), [allocated_unit]),
                                request,
                                request_build.emission_manifest,
                                allocated_dicts,
                                instruction=instruction,
                                answer_options=options,
                            ),
                        }
                        for allocated_unit in allocated_dicts
                        if allocated_unit.get("action") == "local"
                    ]
                policy_results.append(policy_result)
        finally:
            if cloud_client is not None and shared_cloud_client is None:
                cloud_client.unload()
        model_loading = {
            "cloud_model_loaded": cloud_generate_calls > 0,
            "local_model_loaded": False,
            "cloud_model_reused_across_policies": cloud_client is not None and cloud_generate_calls > 1,
                "cloud_client_instances": 1 if cloud_client is not None else 0,
            "cloud_generate_calls": cloud_generate_calls,
        }
        semantic_backend = getattr(fast_tie_estimator, "semantic_backend", None)
        semantic_diag: dict[str, Any] = {}
        if semantic_backend is not None and hasattr(semantic_backend, "diagnostics"):
            semantic_diag = semantic_backend.diagnostics()
        elif semantic_backend is not None:
            semantic_diag = {
                "backend_class": type(semantic_backend).__name__,
                "embedding_cache_size": len(getattr(semantic_backend, "embedding_cache", {})),
                "similarity_cache_size": len(getattr(semantic_backend, "similarity_cache", {})),
                "model_load_count": int(getattr(semantic_backend, "model_load_count", 0)),
                "encode_count": int(getattr(semantic_backend, "encode_count", 0)),
            }
        fast_tie_runtime = {
            "enabled": fast_tie_estimator is not None,
            "semantic_backend_class": type(semantic_backend).__name__ if semantic_backend is not None else None,
            "semantic_model_load_count": int(semantic_diag.get("model_load_count", 0)),
            "embedding_cache_size": int(semantic_diag.get("embedding_cache_size", 0)),
            "similarity_cache_size": int(semantic_diag.get("similarity_cache_size", 0)),
            "semantic_encode_count": int(semantic_diag.get("encode_count", 0)),
            "semantic_encoded_text_count": int(semantic_diag.get("encoded_text_count", 0)),
        }
        for result in policy_results:
            result["metadata"]["model_loading"] = dict(model_loading)
        return {
            "task": task,
            "prompt": prompt,
            "information_units": units,
            "parser_information_units": parser_units,
            "action_candidates_summary": summarize_action_candidates(candidates),
            "policy_results": policy_results,
            "comparison_summary": _comparison_summary(policy_results),
            "metadata": {
                "category_normalization_summary": category_summary,
                "parser_overlap_summary": parser_overlap_summary,
                "cloud_model_path": self.cloud_model_path,
                "local_model_path": self.local_model_path,
                "dry_run": self.dry_run,
                "run_cloud": self.run_cloud,
                "skip_local_refine": self.skip_local_refine,
                "request_format": self.request_format,
                "exposure_estimator": self.exposure_estimator,
                "embedding_model_path": self.embedding_model_path,
                "exposure_components": {
                    "semantic_embeddings": self.enable_exposure_embeddings,
                    "indirect_inference": self.enable_indirect_inference,
                    "joint_exposure": self.enable_joint_exposure,
                    "metadata_exposure": self.enable_metadata_exposure,
                },
                "fast_tie_runtime": fast_tie_runtime,
                **self.fast_tie_config_metadata,
                "semantic_backend": semantic_diag,
                "selected_policies": [policy.name for policy in selected_policies],
                "model_loading": model_loading,
                "threat_model": dict(TE_MSI_THREAT_MODEL),
            },
        }
