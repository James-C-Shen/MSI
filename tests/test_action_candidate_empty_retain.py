from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import ActionCandidate


def test_retain_allows_an_empty_structural_span() -> None:
    candidate = ActionCandidate(
        unit_id="empty-context",
        action=InformationAction.RETAIN,
        transformed_content="",
        visible_to_cloud=True,
    )
    assert candidate.transformed_content == ""


def test_abstract_still_rejects_an_empty_replacement() -> None:
    try:
        ActionCandidate(
            unit_id="empty-abstract",
            action=InformationAction.ABSTRACT,
            transformed_content="",
            visible_to_cloud=True,
        )
    except ValueError as exc:
        assert "requires transformed_content" in str(exc)
    else:
        raise AssertionError("ABSTRACT must require non-empty content")
