from te_msi.allocation.cloud_observation import MinimalCloudBoundaryMaterializer
from te_msi.allocation.msi_representation import materialize_msi_representation
from tests.msi_test_helpers import outcome_for, policy


def test_materialization_uses_policy_support_and_actual_observation():
    value = policy("p", ["local", "abstract", "retain"])
    artifact, observation = MinimalCloudBoundaryMaterializer().materialize(task={}, policy=value)
    msi = materialize_msi_representation(
        outcome=outcome_for(value), cloud_observation=observation,
        utility_threshold=0.8, request_artifact=artifact,
    )
    assert msi.logical_support_unit_ids == value.support_unit_ids
    assert msi.visible_representations == list(observation.visible_information_units)
    assert msi.total_exposure == value.exposure.total_exposure
    assert msi.utility == value.utility.utility
