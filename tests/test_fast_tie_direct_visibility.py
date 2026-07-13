from te_msi.allocation.actions import InformationAction
from te_msi.exposure.direct_visibility import (
    estimate_direct_visibility,
)


def _allocated(
    action,
    transformed=None,
    strategy="",
    visible=True,
    preserves_exact=False,
):
    return {
        "action": action,
        "transformed_content": transformed,
        "visible_to_cloud": visible,
        "metadata": {
            "transform": {
                "strategy": strategy,
                "preserves_exact_value": preserves_exact,
            }
        },
    }


def test_direct_visibility_rule_priority_and_priors():
    unit = {
        "raw_content": "65-year-old",
        "semantic_category": "age",
    }

    assert estimate_direct_visibility(
        unit,
        _allocated(
            "local",
            visible=False,
        ),
    )[0] == 0.0

    assert estimate_direct_visibility(
        unit,
        _allocated(
            "retain",
            "65-year-old",
        ),
    )[0] == 1.0

    assert estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "older adult",
            "age_bucket",
        ),
    )[0] == 0.35

    assert estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "[masked]",
            "masked_identifier",
        ),
    )[0] == 0.05

    assert estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "65-year-old",
            "generic_obfuscate",
        ),
    )[0] == 1.0

    assert estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "patient: 65-year-old",
            "generic_obfuscate",
        ),
    )[0] == 1.0


def test_exact_preserving_transform_has_full_direct_visibility():
    unit = {
        "raw_content": "no history of pneumonia",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "no history of pneumonia",
            "preserve_negated_phrase_for_safety",
            preserves_exact=True,
        ),
    )

    assert score == 1.0
    assert metadata["reason"] == (
        "transform_preserves_exact_value"
    )


def test_actual_cloud_request_overrides_local_action_when_raw_value_leaks():
    unit = {
        "raw_content": "John Smith",
        "semantic_category": "person_name",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "local",
            visible=False,
        ),
        cloud_request_text=(
            "Instruction: Give advice for John Smith."
        ),
    )

    assert score == 1.0
    assert metadata["reason"] == (
        "raw_value_found_in_cloud_request"
    )
    assert metadata[
        "raw_value_found_in_cloud_request"
    ] is True


def test_local_value_without_request_leak_remains_zero():
    unit = {
        "raw_content": "John Smith",
        "semantic_category": "person_name",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "local",
            visible=False,
        ),
        cloud_request_text=(
            "Instruction: Give general medical advice."
        ),
    )

    assert score == 0.0
    assert metadata["reason"] == (
        "local_or_not_visible_and_no_request_leak"
    )


def test_actual_cloud_request_can_show_that_allocated_value_was_not_transmitted():
    unit = {
        "raw_content": "65-year-old",
        "semantic_category": "age",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "older adult",
            "age_bucket",
            visible=True,
        ),
        cloud_request_text=(
            "Only fever is visible."
        ),
    )

    assert score == 0.0
    assert metadata["reason"] == (
        "allocated_value_not_found_in_cloud_request"
    )


def test_string_false_is_not_treated_as_true():
    unit = {
        "raw_content": "secret",
        "semantic_category": "id_doc",
    }

    allocated = _allocated(
        "abstract",
        "hidden value",
        "generic_abstract",
        visible="false",
        preserves_exact="false",
    )

    score, metadata = estimate_direct_visibility(
        unit,
        allocated,
    )

    assert score == 0.0
    assert metadata[
        "declared_visible_to_cloud"
    ] is False
    assert metadata[
        "preserves_exact_value_metadata"
    ] is False


def test_action_enum_and_uppercase_string_are_normalized():
    unit = {
        "raw_content": "65-year-old",
        "semantic_category": "age",
    }

    enum_score, enum_metadata = estimate_direct_visibility(
        unit,
        _allocated(
            InformationAction.OBFUSCATE,
            "older adult",
            "AGE_BUCKET",
        ),
    )

    upper_score, upper_metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "OBFUSCATE",
            "older adult",
            "AGE_BUCKET",
        ),
    )

    assert enum_score == 0.35
    assert upper_score == 0.35

    assert enum_metadata["action"] == "obfuscate"
    assert upper_metadata["action"] == "obfuscate"

    assert enum_metadata["strategy"] == "age_bucket"
    assert upper_metadata["strategy"] == "age_bucket"


def test_unknown_action_uses_conservative_fallback():
    unit = {
        "raw_content": "secret",
        "semantic_category": "id_doc",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "send_to_server",
            "masked",
            "unknown",
        ),
    )

    assert score == 1.0
    assert metadata["reason"] == (
        "unknown_action_conservative_fallback"
    )


def test_structured_identifier_partial_coverage_can_raise_mask_prior():
    unit = {
        "raw_content": "AB123456",
        "semantic_category": "id_doc",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "passport AB12****",
            "masked_identity_document",
        ),
    )

    assert score == 0.5
    assert metadata["reason"] == "partial_coverage"
    assert metadata["partial_coverage_method"] == (
        "structured_character_coverage"
    )


def test_numeric_value_exactly_retained_has_full_partial_coverage():
    unit = {
        "raw_content": "age 65",
        "semantic_category": "age",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "patient aged 65",
            "age_bucket",
        ),
    )

    assert score == 1.0
    assert metadata["reason"] == "partial_coverage"
    assert metadata["partial_coverage_method"] == (
        "numeric_token_coverage"
    )


def test_short_ascii_value_does_not_match_inside_another_word():
    unit = {
        "raw_content": "AI",
        "semantic_category": "organization",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "abstract",
            "train schedule",
            "generic_abstract",
        ),
    )

    assert score == 0.25
    assert metadata[
        "raw_contained_in_transformed"
    ] is False


def test_raw_content_falls_back_to_text_field():
    unit = {
        "text": "HIV",
        "category": "diagnosis",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "HIV diagnosis",
            "generic_obfuscate",
        ),
    )

    assert score == 1.0
    assert metadata[
        "missing_raw_content"
    ] is False


def test_complete_raw_value_inside_longer_text_is_full_visibility():
    unit = {
        "raw_content": "北京协和医院",
        "semantic_category": "hospital",
    }

    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "abstract",
            "患者曾在北京协和医院接受治疗",
            "clinical_category_abstraction",
        ),
    )

    assert score == 1.0
    assert metadata["reason"] == (
        "transformed_content_contains_full_raw_value"
    )


def test_visibility_conflict_is_recorded():
    unit = {
        "raw_content": "HIV",
        "semantic_category": "diagnosis",
    }

    _, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "retain",
            "HIV",
            visible=False,
        ),
    )

    assert metadata[
        "expected_visible_to_cloud"
    ] is True

    assert metadata[
        "declared_visible_to_cloud"
    ] is False

    assert metadata[
        "visibility_conflict"
    ] is True