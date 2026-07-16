import pytest
from te_msi.allocation.schemas import MSIStatus, TEMSIPipelineResult
from tests.msi_test_helpers import outcome_for, policy


@pytest.mark.parametrize("status", list(MSIStatus))
def test_pipeline_result_distinguishes_all_msi_states(status):
    value = policy("p", ["retain"], utility=0.9 if status in {MSIStatus.EXACT, MSIStatus.APPROXIMATE} else 0.2,
                   end_task=status is not MSIStatus.UNEVALUATED)
    outcome = outcome_for(value, status)
    feasible = outcome.feasible
    result = TEMSIPipelineResult(
        task={}, prompt="", information_units=[], allocation_policy=value.to_dict(),
        cloud_observation={}, minimal_cloud_request="", cloud_response="", final_response="",
        metadata={}, msi_status=status.value,
        msi_representation={"status": status.value} if feasible else None,
        search_outcome=outcome.to_dict(),
        selected_policy_role="msi_policy" if feasible else (
            "best_effort_fallback" if status is MSIStatus.INFEASIBLE else "unevaluated_policy"
        ),
        fallback_policy=outcome.fallback_policy.to_dict() if outcome.fallback_policy else None,
    ).to_dict()
    assert {"msi_status", "msi_representation", "search_outcome", "selected_policy_role",
            "allocation_policy", "cloud_observation"} <= result.keys()
    assert (result["msi_representation"] is not None) is feasible
