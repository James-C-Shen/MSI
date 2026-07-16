from te_msi.allocation.cloud_observation import MinimalCloudBoundaryMaterializer
from te_msi.allocation.schemas import AllocationPolicy, ExposureEstimate
from tests.msi_test_helpers import allocated


def test_same_support_can_emit_different_representations():
    retain = AllocationPolicy("retain", [allocated("I1", "retain", content="67 years old")])
    abstract_unit = allocated("I1", "abstract", content="67 years old")
    abstract_unit.transformed_content = "an older adult"
    abstract = AllocationPolicy("abstract", [abstract_unit])
    materializer = MinimalCloudBoundaryMaterializer()
    _, retain_observation = materializer.materialize(task={}, policy=retain)
    _, abstract_observation = materializer.materialize(task={}, policy=abstract)
    retain.exposure = ExposureEstimate(0.6, {})
    abstract.exposure = ExposureEstimate(0.2, {})
    assert retain.support_unit_ids == abstract.support_unit_ids == ["I1"]
    assert retain_observation.visible_information_units != abstract_observation.visible_information_units
    assert retain.exposure.total_exposure != abstract.exposure.total_exposure
