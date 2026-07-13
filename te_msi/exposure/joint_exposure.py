"""Domain-template joint exposure feature for Fast-TIE."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.exposure.schemas import JointExposureRecord, UnitExposureFeatures
from te_msi.exposure.utils import clamp, geometric_mean, noisy_or


MEDICAL_JOINT_TEMPLATES = [
    {
        "name": "direct_identity_condition",
        "slots": [
            {"person_name", "phone_number", "email_address", "id_doc"},
            {"diagnosis", "suspected_diagnosis", "medical_history"},
        ],
        "min_coverage": 1.0,
        "weight": 1.0,
    },
    {
        "name": "quasi_identifier_condition",
        "slots": [
            {"age"},
            {"gender"},
            {"diagnosis", "suspected_diagnosis", "medical_history"},
        ],
        "min_coverage": 1.0,
        "weight": 0.60,
    },
    {
        "name": "location_time_condition",
        "slots": [
            {"hospital", "address", "location"},
            {"date", "travel_date"},
            {"diagnosis", "suspected_diagnosis", "medical_history"},
        ],
        "min_coverage": 1.0,
        "weight": 0.80,
    },
    {
        "name": "clinical_attribute_linkage",
        "slots": [
            {"medication"},
            {"lab_result", "vital_sign"},
            {"diagnosis", "medical_history"},
        ],
        "min_coverage": 0.67,
        "weight": 0.50,
    },
]

TRAVEL_JOINT_TEMPLATES = [
    {
        "name": "identity_destination_date",
        "slots": [
            {"person_name", "email_address", "phone_number"},
            {"destination", "city", "location"},
            {"travel_date", "date"},
        ],
        "min_coverage": 1.0,
        "weight": 0.90,
    },
    {
        "name": "location_date_companions",
        "slots": [
            {"destination", "city", "location"},
            {"travel_date", "date"},
            {"companion"},
        ],
        "min_coverage": 1.0,
        "weight": 0.60,
    },
    {
        "name": "budget_destination_profile",
        "slots": [
            {"budget"},
            {"destination", "city"},
            {"hotel_feature", "hotel_preference"},
        ],
        "min_coverage": 0.67,
        "weight": 0.45,
    },
]


def _templates_for_domain(domain: str) -> list[dict[str, Any]]:
    normalized = str(domain or "").lower()
    return TRAVEL_JOINT_TEMPLATES if "travel" in normalized or "tour" in normalized else MEDICAL_JOINT_TEMPLATES


def estimate_joint_exposure(
    unit_features: list[UnitExposureFeatures],
    domain: str,
    custom_templates: list[dict[str, Any]] | None = None,
) -> tuple[float, list[JointExposureRecord]]:
    templates = custom_templates if custom_templates is not None else _templates_for_domain(domain)
    records: list[JointExposureRecord] = []
    active_scores: list[float] = []
    for template in templates:
        slots = template.get("slots", [])
        slot_scores: list[float] = []
        matched_categories: list[str] = []
        category_scores: dict[str, float] = {}
        for slot_index, slot in enumerate(slots):
            categories = set(slot)
            matches = [
                unit
                for unit in unit_features
                if normalize_semantic_category(unit.semantic_category, domain=domain) in categories
            ]
            if matches:
                best = max(matches, key=lambda unit: unit.learnable_exposure)
                score = clamp(best.learnable_exposure)
                if score > 0:
                    best_category = normalize_semantic_category(best.semantic_category, domain=domain)
                    matched_categories.append(best_category)
                    category_scores[f"slot_{slot_index + 1}:{best_category}"] = score
                slot_scores.append(score)
            else:
                slot_scores.append(0.0)
        coverage = clamp(sum(score > 0 for score in slot_scores) / max(len(slots), 1))
        min_coverage = clamp(template.get("min_coverage", 1.0))
        template_weight = clamp(template.get("weight", 0.0))
        activated = coverage >= min_coverage
        positive_scores = [score for score in slot_scores if score > 0]
        joint_score = (
            clamp(template_weight * coverage * geometric_mean(positive_scores))
            if activated and positive_scores
            else 0.0
        )
        if activated:
            active_scores.append(joint_score)
        records.append(
            JointExposureRecord(
                template_name=str(template.get("name", "unnamed_template")),
                matched_categories=matched_categories,
                category_scores=category_scores,
                coverage=coverage,
                template_weight=template_weight,
                joint_score=joint_score,
                activated=activated,
                metadata={"min_coverage": min_coverage, "slot_scores": slot_scores},
            )
        )
    return noisy_or(active_scores), records
