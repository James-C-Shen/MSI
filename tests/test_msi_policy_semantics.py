from te_msi.allocation.actions import InformationAction
from tests.msi_test_helpers import policy


def test_logical_support_is_defined_only_by_non_local_action():
    value = policy("p", ["local", "abstract", "obfuscate", "retain"])
    assert value.support_unit_ids == [
        unit.unit_id for unit in value.allocated_units
        if unit.action is not InformationAction.LOCAL
    ]
    assert value.support_size == 3
    assert value.to_dict()["action_map"] == {
        "I1": "local", "I2": "abstract", "I3": "obfuscate", "I4": "retain",
    }
