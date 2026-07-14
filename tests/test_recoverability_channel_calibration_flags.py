from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


def test_calibration_flags_are_channel_specific():
    unit = {"id": "I1", "raw_content": "aspirin", "semantic_category": "medication"}
    allocated = {**unit, "unit_id": "I1", "action": "local", "visible_to_cloud": False}
    calibration = {"version": "fast", "min_support": 1, "buckets": {
        "global": {"support": 10, "prior_probability": 0.2},
    }}
    estimate = estimate_fast_recoverability_v2(
        unit, allocated, cloud_request_text="no medication shown", calibration=calibration,
        direct_visibility_metadata={"raw_value_found_in_cloud_request": False, "request_boundary_checked": True},
        mode="final",
    )
    assert estimate.prior_calibrated is True
    assert estimate.target_channel_calibrated is False
    assert estimate.observation_calibrated is False
    assert estimate.calibrated is False
