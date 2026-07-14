from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit
from te_msi.pipeline.action_comparison import build_source_reconstructed_cloud_request


def test_generic_placeholder_does_not_echo_category_value() -> None:
    for raw, category in (("hospital", "hospital"), ("person", "person_name"), ("diagnosis", "diagnosis")):
        unit = AllocatedInformationUnit(
            "I1", raw, category, 0.8, 0.2, InformationAction.LOCAL, None, False,
            span=[0, len(raw)], mention_id="I1", entity_group_id="E1",
        )
        request = build_source_reconstructed_cloud_request(raw, {"task_type": "medical"}, [unit], "Answer.")
        assert "[private detail omitted]" in request
        assert raw not in request.casefold()
