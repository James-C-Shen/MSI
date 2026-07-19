import pytest

from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


def test_signed_positive_and_residual_fields_have_distinct_semantics():
    unit = {"id": "I1", "raw_content": "aspirin", "semantic_category": "medication"}
    allocated = {**unit, "unit_id": "I1", "action": "obfuscate", "visible_to_cloud": True, "metadata": {"strategy": "mask_medication"}}
    estimate = estimate_fast_recoverability_v2(
        unit, allocated, cloud_request_text="aspirin", actual_candidate_count=8,
        direct_visibility=0.25,
        direct_visibility_metadata={"raw_value_found_in_cloud_request": True, "request_boundary_checked": True},
        mode="final",
    )
    assert estimate.signed_prior_delta == pytest.approx(0.875)
    assert estimate.recovery_gain_over_prior == pytest.approx(0.875)
    assert estimate.absolute_residual_over_direct == pytest.approx(0.75)
    assert estimate.normalized_residual_over_direct == pytest.approx(1.0)
    assert estimate.residual_over_direct == estimate.normalized_residual_over_direct
