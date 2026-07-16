import pytest
from te_msi.allocation.cloud_observation import MinimalCloudBoundaryMaterializer
from te_msi.allocation.msi_representation import UnevaluatedMSIError, materialize_msi_representation
from te_msi.allocation.schemas import MSIStatus
from tests.msi_test_helpers import outcome_for, policy


def test_materializer_rejects_unevaluated_outcome():
    value = policy("p", ["retain"], end_task=False)
    artifact, observation = MinimalCloudBoundaryMaterializer().materialize(task={}, policy=value)
    with pytest.raises(UnevaluatedMSIError):
        materialize_msi_representation(
            outcome=outcome_for(value, MSIStatus.UNEVALUATED),
            cloud_observation=observation, utility_threshold=0.8, request_artifact=artifact,
        )
