import pytest

from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


@pytest.mark.parametrize("raw_found,partial,reason", [
    (True, 1.0, "raw_value_found_in_cloud_request"),
    (False, 0.5, "partial_raw_value_only"),
    (False, 0.0, "generic_category_collision"),
])
def test_recoverability_observation_uses_direct_boundary_evidence(raw_found, partial, reason):
    unit = {"id": "I1", "raw_content": "Aspirin 10", "semantic_category": "medication"}
    allocated = {**unit, "unit_id": "I1", "action": "local", "visible_to_cloud": False}
    estimate = estimate_fast_recoverability_v2(
        unit, allocated, cloud_request_text="ASPIRIN, 10", mode="final",
        direct_visibility_metadata={
            "raw_value_found_in_cloud_request": raw_found,
            "request_boundary_checked": True,
            "partial_coverage": partial,
            "reason": reason,
        },
    )
    assert estimate.observation_exact_visible is raw_found
    assert estimate.metadata["request_boundary_evidence"]["partial_coverage"] == partial
    assert (estimate.observation_probability == 1.0) is raw_found
