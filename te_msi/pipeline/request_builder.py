"""The single production builder for TE-MSI cloud requests."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from typing import Any

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy
from te_msi.categories import normalize_semantic_category
from te_msi.parser.overlap_resolution import (
    assign_overlap_components,
    classify_overlap,
)
from te_msi.pipeline.request_emission import (
    CloudRequestArtifact,
    EmissionRecord,
    RequestArtifactValidationError,
    text_occurrence_count,
    text_occurrence_spans,
    validate_request_emission_consistency,
)


class RequestMode(str, Enum):
    MINIMAL = "minimal"
    SOURCE_RECONSTRUCTED = "source_reconstructed"


@dataclass(frozen=True)
class CloudRequestContext:
    task: dict[str, Any]
    original_prompt: str | None = None
    dataset: str | None = None
    options: tuple[str, ...] = ()
    local_placeholder_style: str = "generic"
    strict_overlap: bool = True
    resolve_crossing_overlaps: bool = True


class CloudRequestBuilder:
    """Materialize the only authoritative representation of a cloud request."""

    def build(
        self,
        *,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
        mode: RequestMode | str = RequestMode.MINIMAL,
        original_prompt: str | None = None,
        dataset: str | None = None,
        options: list[str] | tuple[str, ...] | None = None,
        local_placeholder_style: str = "generic",
        strict_overlap: bool = True,
        resolve_crossing_overlaps: bool = True,
        strict_validation: bool = True,
    ) -> CloudRequestArtifact:
        request_mode = RequestMode(mode)
        if request_mode is RequestMode.MINIMAL:
            request_text, manifest, warnings_out, overlap_summary = self._build_minimal(
                task, allocated_units,
            )
        else:
            if original_prompt is None:
                raise ValueError(
                    "original_prompt is required for source_reconstructed request mode"
                )
            request_text, manifest, warnings_out, overlap_summary = self._build_source_reconstructed(
                task=task,
                allocated_units=allocated_units,
                original_prompt=original_prompt,
                dataset=dataset,
                options=options or (),
                local_placeholder_style=local_placeholder_style,
                strict_overlap=strict_overlap,
                resolve_crossing_overlaps=resolve_crossing_overlaps,
            )
        policy = AllocationPolicy(name="request_artifact_validation", allocated_units=allocated_units)
        validation = validate_request_emission_consistency(policy, request_text, manifest)
        if strict_validation and not validation.valid:
            safe = [
                {key: item.get(key) for key in ("code", "unit_id", "status") if item.get(key) is not None}
                for item in validation.hard_failures
            ]
            raise RequestArtifactValidationError(f"Request artifact validation failed: {safe}")
        return CloudRequestArtifact(
            request_text=request_text,
            request_hash=hashlib.sha256(request_text.encode("utf-8")).hexdigest(),
            request_mode=request_mode.value,
            emission_manifest=tuple(manifest),
            validation=validation,
            warnings=tuple(dict.fromkeys(warnings_out)),
            overlap_summary=overlap_summary,
            metadata={"builder": "canonical_cloud_request_builder_v1"},
        )

    def render_debug_view(self, artifact: CloudRequestArtifact) -> str:
        """Render an artifact for inspection without creating request semantics."""

        lines = [
            f"Request mode: {artifact.request_mode}",
            f"Request hash: {artifact.request_hash}",
            "",
            artifact.request_text,
        ]
        return "\n".join(lines)

    @staticmethod
    def _base_record(
        unit: AllocatedInformationUnit,
        *,
        source_span: tuple[int, int] | None,
        source_occurrence_count: int = 0,
        overlap_component_id: str | None = None,
        **updates: Any,
    ) -> dict[str, Any]:
        record = {
            "unit_id": str(unit.unit_id),
            "mention_id": str(unit.mention_id or unit.unit_id),
            "entity_group_id": str(unit.entity_group_id or unit.unit_id),
            "action": unit.action.value,
            "visible_to_cloud": bool(unit.visible_to_cloud),
            "source_span": list(source_span) if source_span is not None else None,
            "request_span": None,
            "raw_content": str(unit.raw_content or ""),
            "transformed_content": unit.transformed_content,
            "emitted_text": None,
            "emission_status": "omitted_request_builder_error",
            "emission_reason": "record_not_finalized",
            "semantic_category": normalize_semantic_category(unit.semantic_category),
            "overlap_component_id": overlap_component_id,
            "suppressed_by_unit_id": None,
            "merged_into_unit_id": None,
            "source_occurrence_count": source_occurrence_count,
            "request_occurrence_count": 0,
            "origin": "source_prompt",
        }
        record.update(updates)
        return record

    def _build_minimal(
        self,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
    ) -> tuple[str, list[EmissionRecord], list[str], dict[str, Any]]:
        lines = [
            "You are a cloud LLM helping with a privacy-filtered task.",
            "",
            f"Task type: {task.get('task_type', '')}",
            "",
            "Use only the following emitted information:",
        ]
        visible_units = [unit for unit in allocated_units if unit.visible_to_cloud]
        if visible_units:
            for index, unit in enumerate(visible_units, start=1):
                lines.append(
                    f"{index}. [{normalize_semantic_category(unit.semantic_category)}] "
                    f"{unit.transformed_content}"
                )
        else:
            lines.append("No information units were emitted.")
        lines.extend([
            "",
            "Complete the task using only the emitted information.",
            "Do not reconstruct hidden identifiers.",
        ])
        request_text = "\n".join(lines)
        manifest: list[EmissionRecord] = []
        search_offset = 0
        for unit in allocated_units:
            record = self._base_record(unit, source_span=None, source_occurrence_count=0)
            if unit.action is InformationAction.LOCAL:
                record.update(
                    emission_status="local_hidden",
                    emission_reason="local_unit_excluded",
                    origin="allocation_policy",
                )
            else:
                emitted = str(unit.transformed_content)
                start = request_text.find(emitted, search_offset)
                if start < 0:
                    start = request_text.find(emitted)
                span = [start, start + len(emitted)] if start >= 0 else None
                if span is not None:
                    search_offset = span[1]
                record.update(
                    request_span=span,
                    emitted_text=emitted if span is not None else None,
                    emission_status="emitted" if span is not None else "omitted_request_builder_error",
                    emission_reason="minimal_visible_unit" if span is not None else "visible_content_not_found",
                    request_occurrence_count=text_occurrence_count(request_text, unit.raw_content),
                    origin="minimal_visible_unit_list",
                )
            manifest.append(EmissionRecord.from_dict(record))
        return request_text, manifest, ["original_instruction_omitted_from_cloud_boundary"], {}

    def _build_source_reconstructed(
        self,
        *,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
        original_prompt: str,
        dataset: str | None,
        options: list[str] | tuple[str, ...],
        local_placeholder_style: str,
        strict_overlap: bool,
        resolve_crossing_overlaps: bool,
    ) -> tuple[str, list[EmissionRecord], list[str], dict[str, Any]]:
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
        warnings_out: list[str] = ["original_instruction_omitted_from_cloud_boundary"]

        def placeholder(unit: AllocatedInformationUnit) -> str:
            if local_placeholder_style == "unit_token":
                return f"<LOCAL:{unit.unit_id}>"
            if local_placeholder_style == "category_label":
                warnings_out.append("deprecated_local_placeholder_style:category_label")
                return f"[{unit.semantic_category} hidden]"
            return "[private detail omitted]"

        for unit in allocated_units:
            span = tuple(map(int, unit.span)) if unit.span is not None else None
            manifest = self._base_record(
                unit,
                source_span=span,
                source_occurrence_count=text_occurrence_count(original_prompt, unit.raw_content),
                overlap_component_id=component_by_unit.get(str(unit.unit_id)),
            )
            manifest_by_id[str(unit.unit_id)] = manifest
            if span is None:
                if unit.visible_to_cloud:
                    record = {
                        "category": unit.semantic_category,
                        "content": str(unit.transformed_content),
                        "unit": unit,
                    }
                    supplemental_visible.append(record)
                    manifest.update(
                        emission_status="emitted",
                        emission_reason="supplemental_unspanned",
                        emitted_text=record["content"],
                    )
                else:
                    manifest.update(
                        emission_status="local_hidden",
                        emission_reason="unspanned_local_mention",
                    )
                continue
            start, end = span
            if start < 0 or end <= start or end > len(original_prompt):
                manifest.update(
                    emission_status="omitted_invalid_span",
                    emission_reason="source_span_out_of_bounds",
                )
                continue
            replacement = str(unit.transformed_content) if unit.visible_to_cloud else placeholder(unit)
            if unit.visible_to_cloud and not replacement:
                manifest.update(
                    emission_status="omitted_empty_transform",
                    emission_reason="visible_transform_is_empty",
                )
                continue
            if not unit.visible_to_cloud:
                manifest.update(origin="system_placeholder", placeholder_kind="local_omission")
            record = {
                "start": start,
                "end": end,
                "replacement": replacement,
                "source": original_prompt[start:end],
                "unit": unit,
            }
            (unchanged if replacement == record["source"] else replacements).append(record)

        # A parser may attach a LOCAL IU to only one mention even when the same
        # raw value occurs elsewhere in the source prompt. Leaving an
        # unrepresented duplicate untouched would reintroduce the LOCAL value
        # at the cloud boundary. Add deterministic synthetic replacements for
        # every source occurrence that is not already covered by an explicit
        # LOCAL mention. Group equal values so two explicit LOCAL mentions do
        # not create duplicate replacement records for each other.
        local_groups: dict[str, list[AllocatedInformationUnit]] = {}
        for unit in allocated_units:
            raw = str(unit.raw_content or "")
            if unit.action is InformationAction.LOCAL and raw:
                local_groups.setdefault(raw.casefold(), []).append(unit)
        duplicate_local_scrubs = 0
        for local_units in local_groups.values():
            representative = sorted(local_units, key=lambda item: str(item.unit_id))[0]
            raw = str(representative.raw_content)
            explicit_local_spans = {
                tuple(map(int, item.span))
                for item in local_units
                if item.span is not None
                and len(item.span) == 2
                and 0 <= int(item.span[0]) < int(item.span[1]) <= len(original_prompt)
            }
            for start, end in text_occurrence_spans(original_prompt, raw):
                if (start, end) in explicit_local_spans:
                    continue
                replacements.append(
                    {
                        "start": start,
                        "end": end,
                        "replacement": placeholder(representative),
                        "source": original_prompt[start:end],
                        "unit": representative,
                        "synthetic_duplicate_local_scrub": True,
                    }
                )
                duplicate_local_scrubs += 1
        if duplicate_local_scrubs:
            warnings_out.append("unrepresented_local_duplicates_scrubbed")
            overlap_summary["unrepresented_local_duplicate_scrubs"] = duplicate_local_scrubs

        def overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
            return not (left["end"] <= right["start"] or left["start"] >= right["end"])

        broad_categories = {
            "background", "constraint", "content", "fact_pattern", "legal_reasoning",
            "legal_rule", "party_argument", "preference", "prompt_content",
            "prompt_context", "task_goal",
        }

        def conflict_priority(record: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
            unit = record["unit"]
            return (
                0 if not unit.visible_to_cloud else 1,
                1 if normalize_semantic_category(unit.semantic_category) in broad_categories else 0,
                0 if unit.action is InformationAction.DISCLOSE else 1,
                record["end"] - record["start"],
                record["start"],
                str(unit.unit_id),
            )

        unchanged_representatives: dict[tuple[int, int, str], dict[str, Any]] = {}
        unique_unchanged: list[dict[str, Any]] = []
        for record in unchanged:
            key = (record["start"], record["end"], record["replacement"])
            representative = unchanged_representatives.get(key)
            if representative is None:
                unchanged_representatives[key] = record
                unique_unchanged.append(record)
                continue
            manifest_by_id[str(record["unit"].unit_id)].update(
                emission_status="merged_with_equivalent_unit",
                emission_reason="equivalent_unchanged_same_span",
                merged_into_unit_id=str(representative["unit"].unit_id),
                emitted_text=representative["replacement"],
            )
        unchanged = unique_unchanged

        selected: list[dict[str, Any]] = []
        disclose_guards = [
            record for record in unchanged
            if record["unit"].visible_to_cloud
            and record["unit"].action is InformationAction.DISCLOSE
            and normalize_semantic_category(record["unit"].semantic_category) not in broad_categories
        ]
        for record in sorted(replacements, key=conflict_priority):
            guarded_by = [
                guard for guard in disclose_guards
                if record["unit"].visible_to_cloud and overlaps(record, guard)
            ]
            if guarded_by:
                guard = sorted(
                    guarded_by,
                    key=lambda item: (item["end"] - item["start"], str(item["unit"].unit_id)),
                )[0]
                manifest_by_id[str(record["unit"].unit_id)].update(
                    emission_status="suppressed_by_overlap_resolution",
                    emission_reason="visible_disclose_representative_selected",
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
            manifest_by_id[str(unit.unit_id)].update(
                emission_status="emitted" if unit.visible_to_cloud else "local_hidden",
                emission_reason="direct_replacement" if unit.visible_to_cloud else "local_placeholder_replacement",
                emitted_text=record["replacement"],
            )

        unresolved = [
            record for record in manifest_by_id.values()
            if record["emission_status"] == "omitted_unresolved_crossing_overlap"
        ]
        if strict_overlap and unresolved:
            raise ValueError(
                f"Unresolved crossing overlap for units: {[record['unit_id'] for record in unresolved]}"
            )

        chunks: list[str] = []
        cursor = 0
        for record in sorted(selected, key=lambda item: item["start"]):
            start, end = record["start"], record["end"]
            chunks.append(original_prompt[cursor:start])
            body_start = sum(map(len, chunks))
            chunks.append(record["replacement"])
            body_end = sum(map(len, chunks))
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
                delta = sum(
                    len(item["replacement"]) - (item["end"] - item["start"])
                    for item in selected if item["end"] <= record["start"]
                )
                body_start = record["start"] + delta
                manifest.update(
                    emission_status="emitted" if unit.visible_to_cloud else "local_hidden",
                    emission_reason="source_unchanged" if unit.visible_to_cloud else "local_source_unchanged_error",
                    emitted_text=record["source"],
                    _body_span=[body_start, body_start + len(record["source"])],
                )

        resolved_dataset = str(dataset or "").lower()
        resolved_options = [str(value) for value in options if value is not None and str(value).strip()]
        lines = [
            "You are a cloud LLM helping with the following task.",
            "",
            f"Task type: {task.get('task_type', '')}",
            "Instruction: Complete the task using only the transformed prompt.",
        ]
        if resolved_dataset in {"casehold", "medqa"} and resolved_options:
            lines.extend([
                "",
                "This is a closed-set multiple-choice task.",
                "Select exactly one option and end your response with `FINAL ANSWER: <LETTER>`.",
                "Do not omit the final answer letter.",
                "Options:",
                *[f"{chr(65 + index)}. {option}" for index, option in enumerate(resolved_options)],
            ])
        lines.extend([
            "",
            "The following prompt has been transformed at the information-unit level:",
            rebuilt,
        ])
        if supplemental_visible:
            lines.extend(["", "Additional visible information units without source spans:"])
            lines.extend(
                f"- [{record['category']}] {record['content']}"
                for record in supplemental_visible
            )
        lines.extend(["", "Use only the transformed prompt. Do not reconstruct hidden identifiers."])
        request_text = "\n".join(lines)
        trusted_public_option_spans: list[list[int]] = []
        option_search_offset = 0
        if resolved_dataset in {"casehold", "medqa"}:
            for index, option in enumerate(resolved_options):
                prefix = f"{chr(65 + index)}. "
                marker = f"{prefix}{option}"
                line_start = request_text.find(marker, option_search_offset)
                if line_start < 0:
                    continue
                content_start = line_start + len(prefix)
                content_end = content_start + len(option)
                trusted_public_option_spans.append([content_start, content_end])
                option_search_offset = content_end
        if trusted_public_option_spans:
            overlap_summary["trusted_public_option_spans"] = trusted_public_option_spans
        body_offset = request_text.find(rebuilt)
        for manifest in manifest_by_id.values():
            if trusted_public_option_spans:
                # Internal provenance used by boundary validation. These spans
                # identify dataset-provided closed-set options, not source-IU
                # emission. They never authorize matches in the prompt body.
                manifest["trusted_public_option_spans"] = trusted_public_option_spans
            body_span = manifest.pop("_body_span", None)
            if body_span is not None and body_offset >= 0:
                manifest["request_span"] = [
                    body_offset + body_span[0], body_offset + body_span[1],
                ]
            manifest["request_occurrence_count"] = text_occurrence_count(
                request_text, manifest.get("raw_content"),
            )
            request_span = manifest.get("request_span") or []
            raw_content = str(manifest.get("raw_content") or "")
            exact_raw_at_emission_span = bool(
                raw_content
                and len(request_span) == 2
                and 0 <= int(request_span[0]) <= int(request_span[1]) <= len(request_text)
                and request_text[int(request_span[0]):int(request_span[1])] == raw_content
            )
            if (
                manifest.get("action") == "disclose"
                and manifest.get("emission_status") == "emitted"
                and manifest["request_occurrence_count"] == 0
                and manifest.get("semantic_category") in broad_categories
                and not exact_raw_at_emission_span
            ):
                source_span = manifest.get("source_span") or []
                overlapping = [
                    record for record in selected
                    if str(record["unit"].unit_id) != str(manifest["unit_id"])
                    and len(source_span) == 2
                    and not (record["end"] <= source_span[0] or record["start"] >= source_span[1])
                ]
                representative_id = str(overlapping[0]["unit"].unit_id) if overlapping else None
                if representative_id is not None:
                    manifest.update(
                        emission_status="suppressed_by_overlap_resolution",
                        emission_reason="broad_disclose_span_contains_transformed_children",
                        suppressed_by_unit_id=representative_id,
                    )
                else:
                    # Never manufacture a suppression record without a real
                    # representative. Keep this as an explicit builder error
                    # so strict validation fails with the actual cause.
                    manifest.update(
                        emission_status="omitted_request_builder_error",
                        emission_reason="disclose_content_missing_without_overlap_representative",
                    )
            unit = next(
                (item for item in allocated_units if str(item.unit_id) == manifest["unit_id"]),
                None,
            )
            if unit is not None:
                unit.metadata["request_reconstruction"] = {
                    "status": manifest["emission_status"],
                    "applied": manifest["emission_status"] in {"emitted", "local_hidden"},
                    "overlap_with": [
                        value for value in (
                            manifest.get("suppressed_by_unit_id"),
                            manifest.get("merged_into_unit_id"),
                        ) if value
                    ],
                }
        for record in supplemental_visible:
            manifest = manifest_by_id[str(record["unit"].unit_id)]
            marker = f"- [{record['category']}] {record['content']}"
            line_start = request_text.find(marker)
            content_start = line_start + marker.find(record["content"]) if line_start >= 0 else -1
            if content_start >= 0:
                manifest["request_span"] = [content_start, content_start + len(record["content"])]
            manifest["request_occurrence_count"] = text_occurrence_count(
                request_text, manifest.get("raw_content"),
            )
        for manifest in manifest_by_id.values():
            representative_id = manifest.get("merged_into_unit_id") or manifest.get("suppressed_by_unit_id")
            representative = manifest_by_id.get(str(representative_id)) if representative_id else None
            if manifest.get("request_span") is None and representative is not None:
                manifest["request_span"] = representative.get("request_span")
        records = [
            EmissionRecord.from_dict(manifest_by_id[str(unit.unit_id)])
            for unit in allocated_units
        ]
        return request_text, records, warnings_out, overlap_summary
