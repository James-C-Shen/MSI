from __future__ import annotations

import pytest

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.exposure.direct_visibility import (
    DIRECT_VISIBILITY_ESTIMATOR_VERSION,
    estimate_direct_visibility,
)
from te_msi.exposure.fast_tie import FastTIEEstimator


def _allocated(
    action: object,
    transformed: object = None,
    *,
    visible: object = True,
    strategy: str = "generic_abstract",
    preserves_exact: object = False,
) -> dict[str, object]:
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


def test_local_request_boundary_regression() -> None:
    unit = {"raw_content": "John Smith", "semantic_category": "person_name"}

    private_score, private_metadata = estimate_direct_visibility(
        unit,
        _allocated("local", visible=False),
        cloud_request_text="Give general advice.",
    )
    leaked_score, leaked_metadata = estimate_direct_visibility(
        unit,
        _allocated("local", visible=False),
        cloud_request_text="Give advice for John Smith.",
    )

    assert private_score == 0.0
    assert private_metadata["request_boundary_checked"] is True
    assert leaked_score == 1.0
    assert leaked_metadata["reason"] == "raw_value_found_in_cloud_request"


@pytest.mark.parametrize("action", ["abstract", "obfuscate"])
def test_transformed_text_containing_complete_raw_is_full_visibility(action: str) -> None:
    score, metadata = estimate_direct_visibility(
        {"raw_content": "AB123456", "semantic_category": "id_doc"},
        _allocated(action, "identifier AB123456 provided"),
    )

    assert score == 1.0
    assert metadata["reason"] == "transformed_content_contains_full_raw_value"


def test_retain_and_string_false_regressions() -> None:
    unit = {"raw_content": "secret", "semantic_category": "id_doc"}

    retain_score, _ = estimate_direct_visibility(
        unit,
        _allocated("retain", "secret", preserves_exact="false"),
    )
    hidden_score, hidden_metadata = estimate_direct_visibility(
        unit,
        _allocated("abstract", "hidden value", visible="false", preserves_exact="false"),
    )

    assert retain_score == 1.0
    assert hidden_score == 0.0
    assert hidden_metadata["declared_visible_to_cloud"] is False
    assert hidden_metadata["preserves_exact_value_metadata"] is False


def test_unknown_action_is_conservative_and_not_silently_local() -> None:
    score, metadata = estimate_direct_visibility(
        {"raw_content": "secret", "semantic_category": "id_doc"},
        _allocated("send_to_server", "masked", strategy="unknown"),
    )

    assert score == 1.0
    assert metadata["action"] == "send_to_server"
    assert metadata["reason"] == "unknown_action_conservative_fallback"


def test_unknown_action_remains_conservative_with_final_request() -> None:
    score, metadata = estimate_direct_visibility(
        {"raw_content": "secret", "semantic_category": "id_doc"},
        _allocated("send_to_server", "masked", strategy="unknown"),
        cloud_request_text="No allocated value appears here.",
    )
    assert score == 1.0
    assert metadata["reason"] == "unknown_action_conservative_fallback"


def test_partial_coverage_is_bounded_and_is_a_score_floor() -> None:
    score, metadata = estimate_direct_visibility(
        {"raw_content": "AB123456", "semantic_category": "id_doc"},
        _allocated(
            "obfuscate",
            "passport AB12****",
            strategy="masked_identity_document",
        ),
    )

    coverage = metadata["partial_coverage"]
    assert 0.0 <= coverage <= 1.0
    assert score >= coverage


def test_formal_fast_tie_path_records_v2_and_checks_request_boundary() -> None:
    unit = {
        "id": "I1",
        "raw_content": "John Smith",
        "semantic_category": "person_name",
        "privacy_risk": 0.9,
        "task_dependency": 0.1,
    }
    allocated = {
        **_allocated("local", visible=False),
        "unit_id": "I1",
        "raw_content": "John Smith",
        "semantic_category": "person_name",
        "privacy_risk": 0.9,
        "task_dependency": 0.1,
    }
    result = FastTIEEstimator().estimate(
        task={"task_type": "general_qa"},
        information_units=[unit],
        allocation_policy={"allocated_units": [allocated]},
        cloud_observation={"visible_information_units": []},
        minimal_cloud_request="Give general advice.",
    )

    metadata = result.unit_exposures[0].metadata["direct_visibility"]
    assert metadata["estimator_version"] == DIRECT_VISIBILITY_ESTIMATOR_VERSION
    assert metadata["request_boundary_checked"] is True


def test_candidate_precompute_is_explicitly_unchecked_without_final_request() -> None:
    unit = {
        "id": "I1",
        "raw_content": "65-year-old",
        "semantic_category": "age",
        "privacy_risk": 0.5,
        "task_dependency": 0.5,
    }
    candidates = ActionCandidateGenerator().generate([unit], {"task_type": "general_qa"})

    precomputed = FastTIEEstimator().precompute_candidate_features([unit], candidates)

    metadata = precomputed["I1"]["obfuscate"]["metadata"]["direct_visibility"]
    assert metadata["estimator_version"] == DIRECT_VISIBILITY_ESTIMATOR_VERSION
    assert metadata["request_boundary_checked"] is False
