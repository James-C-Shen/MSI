from hashlib import sha256

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, CloudObservation
from te_msi.pipeline.request_builder import CloudRequestBuilder


def build(raw="fever"):
    unit = AllocatedInformationUnit(
        "I1", raw, "symptom", 0.5, 0.5,
        InformationAction.RETAIN, None, True,
    )
    artifact = CloudRequestBuilder().build(
        task={"task_type": "medical"}, allocated_units=[unit],
    )
    observation = CloudObservation.from_request_artifact(
        task={"task_type": "medical"}, artifact=artifact, allocated_units=[unit],
    )
    return artifact, observation


def test_request_hash_is_deterministic_and_observation_bound() -> None:
    first, observation = build()
    second, _ = build()
    changed, _ = build("cough")
    expected = sha256(first.request_text.encode("utf-8")).hexdigest()
    assert first.request_hash == expected == observation.request_hash
    assert second.request_hash == first.request_hash
    assert changed.request_hash != first.request_hash

