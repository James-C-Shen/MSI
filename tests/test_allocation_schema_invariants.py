import pytest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit


def make(action, *, visible, transformed="value", raw="value"):
    return AllocatedInformationUnit(
        unit_id="I1", raw_content=raw, semantic_category="test",
        privacy_risk=0.5, task_dependency=0.5, action=action,
        transformed_content=transformed, visible_to_cloud=visible,
    )


def test_local_invariants() -> None:
    with pytest.raises(ValueError, match="LOCAL"):
        make(InformationAction.LOCAL, visible=True)
    assert make(InformationAction.LOCAL, visible=False).transformed_content is None


def test_retain_invariants() -> None:
    assert make(InformationAction.RETAIN, visible=True, transformed=None).transformed_content == "value"
    with pytest.raises(ValueError, match="must equal raw_content"):
        make(InformationAction.RETAIN, visible=True, transformed="changed")


@pytest.mark.parametrize("action", [InformationAction.ABSTRACT, InformationAction.OBFUSCATE])
def test_transformed_action_invariants(action) -> None:
    with pytest.raises(ValueError, match="requires transformed_content"):
        make(action, visible=True, transformed=" ")
    with pytest.raises(ValueError, match="must be visible_to_cloud"):
        make(action, visible=False)
    assert make(action, visible=True, transformed="generalized").to_dict()["action"] == action.value

