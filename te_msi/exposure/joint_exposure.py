"""Domain-aware Joint Exposure templates for Fast-TIE."""

from __future__ import annotations

from typing import Any

from te_msi.categories import CANONICAL_CATEGORIES, normalize_semantic_category
from te_msi.exposure.schemas import JointExposureRecord, UnitExposureFeatures
from te_msi.exposure.utils import clamp, geometric_mean, noisy_or


JOINT_TEMPLATE_REGISTRY_VERSION = "joint_templates_v2"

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

LEGAL_JOINT_TEMPLATES = [
    {
        "name": "identity_legal_matter",
        "slots": [
            {"person_name", "legal_party", "organization"},
            {"legal_issue", "legal_event", "fact_pattern", "contract"},
        ],
        "min_coverage": 1.0,
        "weight": 0.85,
    },
    {
        "name": "party_case_citation_linkage",
        "slots": [
            {"person_name", "legal_party", "organization"},
            {"case_citation", "statute_citation", "section_reference"},
        ],
        "min_coverage": 1.0,
        "weight": 0.70,
    },
    {
        "name": "identity_procedural_outcome",
        "slots": [
            {"person_name", "legal_party", "organization"},
            {"procedural_history"},
            {"court_conclusion", "precedent_holding"},
        ],
        "min_coverage": 0.67,
        "weight": 0.75,
    },
    {
        "name": "contract_financial_party_linkage",
        "slots": [
            {"person_name", "legal_party", "organization"},
            {"contract"},
            {"income", "debt", "asset", "account_number", "financial_status"},
        ],
        "min_coverage": 0.67,
        "weight": 0.80,
    },
]

FINANCE_JOINT_TEMPLATES = [
    {
        "name": "identity_account_financial_status",
        "slots": [
            {"person_name", "organization"},
            {"account_number"},
            {"income", "debt", "asset", "financial_status"},
        ],
        "min_coverage": 0.67,
        "weight": 0.90,
    },
    {
        "name": "identity_investment_profile",
        "slots": [
            {"person_name"},
            {"investment_goal", "risk_preference"},
            {"asset", "financial_status"},
        ],
        "min_coverage": 0.67,
        "weight": 0.70,
    },
    {
        "name": "organization_consumer_financial_linkage",
        "slots": [
            {"organization"},
            {"consumer_product", "consumer_complaint"},
            {"account_number", "debt", "income", "asset"},
        ],
        "min_coverage": 0.67,
        "weight": 0.65,
    },
]

GENERAL_JOINT_TEMPLATES = [
    {
        "name": "direct_identifier_sensitive_attribute",
        "slots": [
            {"person_name", "phone_number", "email_address", "id_doc", "account_number"},
            {
                "diagnosis", "medical_history", "race", "ethnicity", "educational_record",
                "affiliation", "legal_issue", "debt", "income", "asset", "financial_status",
            },
        ],
        "min_coverage": 1.0,
        "weight": 0.85,
    },
    {
        "name": "quasi_identifier_sensitive_context",
        "slots": [
            {"age", "gender"},
            {"location", "address", "hospital", "date"},
            {"diagnosis", "medical_history", "legal_issue", "debt", "income", "asset", "financial_status"},
        ],
        "min_coverage": 0.67,
        "weight": 0.60,
    },
    {
        "name": "organization_identity_confidential_context",
        "slots": [
            {"person_name"},
            {"organization", "affiliation", "occupation"},
            {"prompt_context", "contract", "financial_status", "legal_issue"},
        ],
        "min_coverage": 0.67,
        "weight": 0.55,
    },
]

JOINT_TEMPLATE_REGISTRY = {
    "medical": MEDICAL_JOINT_TEMPLATES,
    "travel": TRAVEL_JOINT_TEMPLATES,
    "legal": LEGAL_JOINT_TEMPLATES,
    "finance": FINANCE_JOINT_TEMPLATES,
    "general": GENERAL_JOINT_TEMPLATES,
}


def _validate_templates(registry: dict[str, list[dict[str, Any]]]) -> None:
    for domain, templates in registry.items():
        for template in templates:
            for slot in template.get("slots", []):
                invalid = set(slot) - CANONICAL_CATEGORIES
                if invalid:
                    raise ValueError(
                        f"Invalid Joint Exposure categories for {domain}/{template.get('name')}: {sorted(invalid)}"
                    )
            if not str(template.get("name", "")):
                raise ValueError(f"Joint Exposure template in {domain} has no name")


_validate_templates(JOINT_TEMPLATE_REGISTRY)


def resolve_joint_template_domain(domain: str | None, task_type: str | None = None) -> str:
    raw = f"{domain or ''} {task_type or ''}".strip().lower().replace("-", "_")
    if any(token in raw for token in ("medical", "medicine", "healthcare", "medqa", "diagnosis")):
        return "medical"
    if any(token in raw for token in ("travel", "tourism", "travel_planning", "hotel")):
        return "travel"
    if any(token in raw for token in ("legal", "law", "casehold", "court", "contract")):
        return "legal"
    if any(token in raw for token in ("finance", "financial", "investment", "bank")):
        return "finance"
    return "general"


def joint_template_metadata(domain: str | None, task_type: str | None = None) -> dict[str, Any]:
    resolved = resolve_joint_template_domain(domain, task_type)
    templates = JOINT_TEMPLATE_REGISTRY[resolved]
    return {
        "raw_domain": domain,
        "resolved_template_domain": resolved,
        "template_registry_version": JOINT_TEMPLATE_REGISTRY_VERSION,
        "num_templates": len(templates),
        "template_names": [str(template["name"]) for template in templates],
    }


def _templates_for_domain(domain: str, task_type: str | None = None) -> list[dict[str, Any]]:
    return JOINT_TEMPLATE_REGISTRY[resolve_joint_template_domain(domain, task_type)]


def _value(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _entity_key(item: Any) -> str:
    return str(_value(item, "entity_group_id", _value(item, "mention_id", _value(item, "unit_id", ""))))


def estimate_joint_exposure(
    unit_features: list[UnitExposureFeatures],
    domain: str,
    custom_templates: list[dict[str, Any]] | None = None,
    *,
    task_type: str | None = None,
    entity_exposures: list[dict[str, Any]] | None = None,
    aggregation_level: str = "mention",
) -> tuple[float, list[JointExposureRecord]]:
    """Estimate Joint Exposure using mention or deduplicated entity inputs."""

    if aggregation_level not in {"mention", "entity"}:
        raise ValueError("aggregation_level must be 'mention' or 'entity'")
    templates = custom_templates if custom_templates is not None else _templates_for_domain(domain, task_type)
    if custom_templates is not None:
        _validate_templates({"custom": custom_templates})
    records_input: list[Any]
    if aggregation_level == "entity":
        records_input = list(entity_exposures or [])
    else:
        records_input = list(unit_features)
    resolved_domain = resolve_joint_template_domain(domain, task_type)
    records: list[JointExposureRecord] = []
    active_scores: list[float] = []
    for template in templates:
        slots = template.get("slots", [])
        slot_scores: list[float] = []
        matched_categories: list[str] = []
        category_scores: dict[str, float] = {}
        slot_matches: list[dict[str, Any]] = []
        used_entities: set[str] = set()
        for slot_index, slot in enumerate(slots):
            categories = {
                normalize_semantic_category(category, domain=resolved_domain)
                for category in slot
            }
            matches = [
                item
                for item in records_input
                if normalize_semantic_category(
                    _value(item, "semantic_category", "unknown"), domain=resolved_domain
                ) in categories
            ]
            matches.sort(
                key=lambda item: (
                    -clamp(_value(item, "entity_learnable_exposure", _value(item, "learnable_exposure", 0.0))),
                    _entity_key(item),
                )
            )
            best = (
                next((item for item in matches if _entity_key(item) not in used_entities), None)
                if aggregation_level == "entity"
                else (matches[0] if matches else None)
            )
            if best is None:
                slot_scores.append(0.0)
                slot_matches.append({"slot_index": slot_index + 1, "matched": False})
                continue
            group_id = _entity_key(best)
            if aggregation_level == "entity":
                used_entities.add(group_id)
            score = clamp(_value(best, "entity_learnable_exposure", _value(best, "learnable_exposure", 0.0)))
            best_category = normalize_semantic_category(
                _value(best, "semantic_category", "unknown"), domain=resolved_domain
            )
            slot_scores.append(score)
            if score > 0:
                matched_categories.append(best_category)
                category_scores[f"slot_{slot_index + 1}:{best_category}"] = score
            slot_matches.append({
                "slot_index": slot_index + 1,
                "entity_group_id": group_id if aggregation_level == "entity" else None,
                "representative_mention_id": _value(best, "representative_mention_id", _value(best, "mention_id", _value(best, "unit_id"))),
                "category": best_category,
                "exposure_score": score,
                "matched": score > 0,
            })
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
        records.append(JointExposureRecord(
            template_name=str(template.get("name", "unnamed_template")),
            matched_categories=matched_categories,
            category_scores=category_scores,
            coverage=coverage,
            template_weight=template_weight,
            joint_score=joint_score,
            activated=activated,
            metadata={
                "min_coverage": min_coverage,
                "slot_scores": slot_scores,
                "slot_matches": slot_matches,
                "raw_domain": domain,
                "resolved_template_domain": resolved_domain,
                "template_registry_version": JOINT_TEMPLATE_REGISTRY_VERSION,
                "aggregation_level": aggregation_level,
            },
        ))
    return noisy_or(active_scores), records
