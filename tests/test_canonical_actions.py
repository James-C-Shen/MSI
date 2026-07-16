import pytest

from te_msi import Action
from te_msi.allocation.actions import InformationAction, action_value, normalize_action
from te_msi.allocation.schemas import AllocatedInformationUnit


def test_action_is_the_single_information_action_enum() -> None:
    assert Action is InformationAction
    assert [action.value for action in InformationAction] == [
        "local", "abstract", "obfuscate", "retain",
    ]
    assert not hasattr(InformationAction, "CLOUD")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (InformationAction.LOCAL, InformationAction.LOCAL),
        (0, InformationAction.LOCAL), (1, InformationAction.ABSTRACT),
        (2, InformationAction.OBFUSCATE), (3, InformationAction.RETAIN),
        ("0", InformationAction.LOCAL), ("1", InformationAction.ABSTRACT),
        ("2", InformationAction.OBFUSCATE), ("3", InformationAction.RETAIN),
        ("local", InformationAction.LOCAL), ("ABSTRACT", InformationAction.ABSTRACT),
        ("ObFuScAtE", InformationAction.OBFUSCATE), ("retain", InformationAction.RETAIN),
        ("cloud", InformationAction.RETAIN), ("CLOUD", InformationAction.RETAIN),
        ("Action.LOCAL", InformationAction.LOCAL),
        ("Action.ABSTRACT", InformationAction.ABSTRACT),
        ("Action.OBFUSCATE", InformationAction.OBFUSCATE),
        ("Action.CLOUD", InformationAction.RETAIN),
        ("InformationAction.LOCAL", InformationAction.LOCAL),
        ("InformationAction.ABSTRACT", InformationAction.ABSTRACT),
        ("InformationAction.OBFUSCATE", InformationAction.OBFUSCATE),
        ("InformationAction.RETAIN", InformationAction.RETAIN),
    ],
)
def test_normalize_action_legacy_inputs(value, expected) -> None:
    assert normalize_action(value) is expected
    assert action_value(value) == expected.value


def test_unknown_action_is_strict_by_default() -> None:
    with pytest.raises(ValueError, match="Unknown information action"):
        normalize_action("mystery")
    assert normalize_action("mystery", default=InformationAction.LOCAL) is InformationAction.LOCAL


def test_legacy_cloud_round_trips_as_retain() -> None:
    unit = AllocatedInformationUnit.from_dict({
        "unit_id": "I1", "raw_content": "fever", "semantic_category": "symptom",
        "action": "Action.CLOUD", "visible_to_cloud": True,
        "transformed_content": None,
    })
    assert unit.action is InformationAction.RETAIN
    assert unit.to_dict()["action"] == "retain"

