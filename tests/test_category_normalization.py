from __future__ import annotations

from enum import Enum

import pytest

from te_msi.categories import (
    CANONICAL_CATEGORIES,
    CATEGORY_ALIASES,
    normalize_category_token,
    normalize_information_unit_category,
    normalize_information_units,
    normalize_semantic_category,
    summarize_category_normalization,
    validate_category_aliases,
)
from te_msi.schemas import InformationUnit


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PERSON_NAME", "person_name"),
        ("Person Name", "person_name"),
        ("person-name", "person_name"),
        ("person/name", "person_name"),
        ("person.name", "person_name"),
        ("PersonName", "person_name"),
        ("LabResult", "lab_result"),
        ("IDDocument", "id_document"),
        ("medical  condition", "medical_condition"),
        ("lab result", "lab_result"),
    ],
)
def test_normalize_category_token(raw: str, expected: str) -> None:
    assert normalize_category_token(raw) == expected


class CategoryEnum(Enum):
    PERSON = "Person Name"


def test_normalize_category_token_supports_enum_and_empty_values() -> None:
    assert normalize_category_token(CategoryEnum.PERSON) == "person_name"
    assert normalize_category_token(None) == "unknown"
    assert normalize_category_token("  ") == "unknown"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("person", "person_name"),
        ("name", "person_name"),
        ("phone", "phone_number"),
        ("email", "email_address"),
        ("sex", "gender"),
        ("disease", "diagnosis"),
        ("condition", "diagnosis"),
        ("chief_complaint", "symptom"),
        ("past_history", "medical_history"),
        ("drug", "medication"),
        ("lab", "lab_result"),
        ("vitals", "vital_sign"),
        ("medical_institution", "hospital"),
        ("medical-condition", "diagnosis"),
        ("laboratory-result", "lab_result"),
        ("task-objective", "task_goal"),
        ("task", "task_goal"),
    ],
)
def test_english_aliases(raw: str, expected: str) -> None:
    assert normalize_semantic_category(raw) == expected


def test_normalization_is_idempotent() -> None:
    assert normalize_semantic_category("disease") == "diagnosis"
    assert normalize_semantic_category("diagnosis") == "diagnosis"
    assert normalize_semantic_category(normalize_semantic_category("disease")) == "diagnosis"


def test_unknown_category_modes() -> None:
    assert normalize_semantic_category("invented category") == "unknown"
    with pytest.raises(ValueError, match="normalized_token='invented_category'"):
        normalize_semantic_category("invented category", strict=True)


def test_strict_information_unit_error_contains_context() -> None:
    unit = {"id": "I9", "raw_content": "opaque value", "semantic_category": "invented category"}
    with pytest.raises(ValueError, match="unit_id='I9'") as error:
        normalize_information_unit_category(
            unit,
            domain="medical",
            task_type="medical_diagnosis",
            strict=True,
        )
    message = str(error.value)
    assert "normalized_token='invented_category'" in message
    assert "raw_content_excerpt='opaque value'" in message
    assert "domain='medical'" in message


def test_information_unit_metadata_and_idempotence() -> None:
    unit = {"id": "I1", "raw_content": "HIV", "semantic_category": "Disease"}
    first = normalize_information_unit_category(unit)
    second = normalize_information_unit_category(first)

    assert unit["semantic_category"] == "Disease"
    assert first["semantic_category"] == "diagnosis"
    assert second["semantic_category"] == "diagnosis"
    assert second["metadata"]["original_semantic_category"] == "Disease"
    record = second["metadata"]["category_normalization"]
    assert record["original"] == "Disease"
    assert record["canonical"] == "diagnosis"


def test_information_unit_falls_back_to_legacy_category_fields() -> None:
    unit = {
        "id": "I1",
        "raw_content": "HIV",
        "semantic_category": " ",
        "category": "Disease",
    }
    normalized = normalize_information_unit_category(unit)
    assert normalized["semantic_category"] == "diagnosis"
    assert normalized["metadata"]["original_semantic_category"] == "Disease"


def test_dataclass_units_preserve_type_and_fields() -> None:
    unit = InformationUnit("I1", "HIV", "Disease", start=4, end=7, sensitivity=0.9)
    normalized = normalize_information_unit_category(unit)

    assert isinstance(normalized, InformationUnit)
    assert normalized is not unit
    assert normalized.semantic_category == "diagnosis"
    assert normalized.raw_content == "HIV"
    assert normalized.start == 4 and normalized.end == 7
    assert normalized.privacy_risk == 0.9


def test_batch_order_and_summary() -> None:
    units = [
        {"id": "I2", "raw_content": "Alice", "label": "Name"},
        {"id": "I1", "raw_content": "opaque", "semantic_category": "novel label"},
    ]
    with pytest.warns(RuntimeWarning, match="novel_label"):
        normalized = normalize_information_units(units)
    assert [unit["id"] for unit in normalized] == ["I2", "I1"]
    assert [unit["semantic_category"] for unit in normalized] == ["person_name", "unknown"]
    summary = summarize_category_normalization(normalized)
    assert summary["total_units"] == 2
    assert summary["alias_applied_count"] == 1
    assert summary["unknown_count"] == 1
    assert summary["unknown_rate"] == 0.5


def test_in_place_batch_normalization_preserves_object_identity() -> None:
    unit = {"id": "I1", "raw_content": "HIV", "semantic_category": "Disease"}
    normalized = normalize_information_units([unit], copy_units=False)
    assert normalized[0] is unit
    assert unit["semantic_category"] == "diagnosis"


def test_low_risk_domain_disambiguation() -> None:
    assert normalize_semantic_category("location", text="General Hospital") == "hospital"
    assert normalize_semantic_category("date", domain="travel", task_type="travel_planning") == "travel_date"
    assert normalize_semantic_category("date", domain="medical") == "date"


def test_alias_values_are_canonical_and_no_chinese_aliases_exist() -> None:
    assert set(CATEGORY_ALIASES.values()) <= CANONICAL_CATEGORIES
    assert all(key.isascii() for key in CATEGORY_ALIASES)
    assert not (set(CATEGORY_ALIASES) & CANONICAL_CATEGORIES)


def test_location_disambiguation_recognizes_english_medical_institution() -> None:
    assert normalize_semantic_category(
        "location",
        text="Massachusetts General Medical Institution",
    ) == "hospital"


def test_alias_validation_detects_normalized_key_conflicts_and_bad_targets() -> None:
    with pytest.raises(ValueError, match="Conflicting category aliases"):
        validate_category_aliases(
            {
                "Medical Condition": "diagnosis",
                "medical-condition": "symptom",
            }
        )
    with pytest.raises(ValueError, match="non-canonical target"):
        validate_category_aliases({"new alias": "not_a_category"})
