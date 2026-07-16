import pytest
from te_msi.allocation.cloud_observation import MinimalCloudBoundaryMaterializer
from te_msi.allocation.msi_representation import InfeasibleMSIError, materialize_msi_representation
from te_msi.allocation.schemas import MSIStatus
from tests.msi_test_helpers import outcome_for, policy


def test_materializer_rejects_infeasible_outcome():
    value = policy("p", ["retain"], utility=0.2)
    artifact, observation = MinimalCloudBoundaryMaterializer().materialize(task={}, policy=value)
    with pytest.raises(InfeasibleMSIError):
        materialize_msi_representation(
            outcome=outcome_for(value, MSIStatus.INFEASIBLE),
            cloud_observation=observation, utility_threshold=0.8, request_artifact=artifact,
        )
