"""Category-graph indirect inference feature for Fast-TIE."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.exposure.utils import clamp, noisy_or


MEDICAL_INFERENCE_GRAPH = {
    ("symptom", "diagnosis"): 0.35,
    ("symptom", "suspected_diagnosis"): 0.35,
    ("lab_result", "diagnosis"): 0.55,
    ("vital_sign", "diagnosis"): 0.40,
    ("imaging", "diagnosis"): 0.65,
    ("medication", "diagnosis"): 0.45,
    ("medical_history", "diagnosis"): 0.30,
    ("negated_medical_history", "diagnosis"): 0.20,
    ("age", "diagnosis"): 0.10,
    ("gender", "diagnosis"): 0.08,
    ("diagnosis", "medical_history"): 0.20,
    ("medication", "medical_history"): 0.30,
    ("lab_result", "medical_history"): 0.20,
    ("hospital", "person_name"): 0.05,
    ("address", "person_name"): 0.15,
    ("location", "person_name"): 0.10,
    ("travel_date", "person_name"): 0.05,
    ("age", "person_name"): 0.01,
    ("gender", "person_name"): 0.01,
}

TRAVEL_INFERENCE_GRAPH = {
    ("destination", "address"): 0.05,
    ("travel_date", "address"): 0.05,
    ("companion", "person_name"): 0.03,
    ("destination", "person_name"): 0.02,
    ("budget", "financial_status"): 0.25,
    ("hotel_feature", "health_cond"): 0.15,
    ("accessibility_need", "health_cond"): 0.35,
}


def _domain_graph(domain: str) -> dict[tuple[str, str], float]:
    normalized = str(domain or "").lower()
    if "travel" in normalized or "tour" in normalized:
        return TRAVEL_INFERENCE_GRAPH
    return MEDICAL_INFERENCE_GRAPH


def estimate_indirect_inference(
    target_unit: dict[str, Any],
    all_unit_base_features: list[dict[str, Any]],
    domain: str,
    custom_graph: dict[tuple[str, str], float] | None = None,
) -> tuple[float, dict[str, Any]]:
    graph = custom_graph if custom_graph is not None else _domain_graph(domain)
    target_id = str(target_unit.get("id", target_unit.get("unit_id", "")))
    target_category = normalize_semantic_category(
        target_unit.get("semantic_category", target_unit.get("category", target_unit.get("label", "unknown"))),
        text=str(target_unit.get("raw_content", target_unit.get("text", "")) or ""),
        domain=domain,
    )
    contributors: list[dict[str, Any]] = []
    contributions: list[float] = []
    for source in all_unit_base_features:
        source_id = str(source.get("unit_id", source.get("id", "")))
        if source_id == target_id or not bool(source.get("visible_to_cloud")):
            continue
        source_category = normalize_semantic_category(
            source.get("semantic_category", source.get("category", source.get("label", "unknown"))),
            text=str(source.get("raw_content", source.get("text", "")) or ""),
            domain=domain,
        )
        edge_weight = clamp(graph.get((source_category, target_category), 0.0))
        if edge_weight <= 0:
            continue
        observability = max(
            clamp(source.get("direct_visibility", 0.0)),
            clamp(source.get("recoverability", 0.0)),
            clamp(source.get("semantic_preservation", 0.0)),
        )
        contribution = clamp(edge_weight * observability)
        if contribution <= 0:
            continue
        contributions.append(contribution)
        contributors.append(
            {
                "source_unit_id": source_id,
                "source_category": source_category,
                "edge_weight": edge_weight,
                "source_observability": observability,
                "contribution": contribution,
            }
        )
    return noisy_or(contributions), {
        "domain": domain,
        "target_category": target_category,
        "contributors": contributors,
        "aggregation": "noisy_or",
    }
