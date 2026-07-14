from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


UNIT = {"id": "I1", "raw_content": "aspirin", "semantic_category": "medication"}
ALLOCATED = {**UNIT, "unit_id": "I1", "action": "local", "visible_to_cloud": False}


def test_configured_max_is_proxy_not_formal_prior():
    estimate = estimate_fast_recoverability_v2(
        UNIT, ALLOCATED,
        attacker_knowledge=get_attacker_knowledge_profile("medqa_calibration_pool_white_box_v2"),
        mode="candidate_precompute",
    )
    assert estimate.configured_max_candidates == 16
    assert estimate.actual_candidate_count is None
    assert estimate.prior_probability is None
    assert estimate.prior_proxy == 1 / 16
    assert estimate.closed_set is False
    assert estimate.prior_estimate_kind == "uniform_max_candidate_proxy"


def test_actual_candidate_count_creates_closed_set_prior():
    estimate = estimate_fast_recoverability_v2(
        UNIT, ALLOCATED, actual_candidate_count=8, mode="candidate_precompute",
    )
    assert estimate.actual_candidate_count == 8
    assert estimate.prior_probability == 1 / 8
    assert estimate.closed_set is True
    assert estimate.prior_estimate_kind == "uncalibrated_closed_set"
