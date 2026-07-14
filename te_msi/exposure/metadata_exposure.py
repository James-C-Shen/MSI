"""Metadata-channel exposure feature for Fast-TIE."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.utils import clamp, normalize_text


NATURAL_LABELS = {
    "age": "age:",
    "gender": "gender:",
    "symptom": "symptom:",
    "task_goal": "task goal:",
    "negated_medical_history": "medical history:",
    "medical_history": "medical history:",
    "lab_result": "laboratory result:",
    "vital_sign": "vital sign:",
}


def estimate_metadata_exposure(
    task: dict[str, Any],
    cloud_observation: dict[str, Any],
    minimal_cloud_request: str,
    num_total_units: int,
    config: FastTIEConfig,
) -> tuple[float, dict[str, Any]]:
    request = normalize_text(minimal_cloud_request)
    task_type = normalize_text(task.get("task_type"))
    task_exposure = 1.0 if task_type and task_type in request else 0.0
    visible_units = cloud_observation.get("visible_information_units", [])
    explicitly_labeled = 0
    explicit_labels_found: list[str] = []
    for unit in visible_units:
        category = normalize_semantic_category(
            unit.get("semantic_category", "unknown"),
            text=str(unit.get("content", "") or ""),
            domain=task.get("domain"),
            task_type=task.get("task_type"),
        )
        bracket_label = f"[{category.lower()}]"
        natural_label = NATURAL_LABELS.get(category, f"{category.replace('_', ' ').lower()}:")
        if bracket_label in request or natural_label in request:
            explicitly_labeled += 1
            if category not in explicit_labels_found:
                explicit_labels_found.append(category)
    num_visible_units = len(visible_units)
    label_exposure = clamp(explicitly_labeled / max(num_visible_units, 1))
    count_exposure = clamp(num_visible_units / max(num_total_units, 1))
    request_token_count = max(1, round(len(str(minimal_cloud_request or "").split()) * 1.3))
    length_exposure = clamp(request_token_count / config.metadata_request_token_reference)
    interaction_exposure = 0.0
    metadata_exposure = clamp(
        0.20 * task_exposure
        + 0.30 * label_exposure
        + 0.20 * count_exposure
        + 0.20 * length_exposure
        + 0.10 * interaction_exposure
    )
    return metadata_exposure, {
        "task_exposure": task_exposure,
        "label_exposure": label_exposure,
        "count_exposure": count_exposure,
        "length_exposure": length_exposure,
        "interaction_exposure": interaction_exposure,
        "num_total_units": int(num_total_units),
        "num_visible_units": num_visible_units,
        "request_token_count_estimate": request_token_count,
        "explicit_labels_found": explicit_labels_found,
    }
