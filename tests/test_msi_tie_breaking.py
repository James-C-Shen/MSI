from te_msi.allocation.searcher import msi_policy_selection_key
from tests.msi_test_helpers import policy


def test_tie_breaking_is_deterministic_and_ordered():
    costly = policy("costly", ["retain"], communication_cost=20)
    cheap = policy("cheap", ["retain"], communication_cost=10)
    assert min([costly, cheap], key=msi_policy_selection_key) is cheap
    one = policy("one", ["retain", "local"], communication_cost=10)
    two = policy("two", ["abstract", "retain"], communication_cost=10)
    assert min([two, one], key=msi_policy_selection_key) is one
    high = policy("high", ["retain"], utility=0.95, communication_cost=10)
    low = policy("low", ["retain"], utility=0.85, communication_cost=10)
    assert min([low, high], key=msi_policy_selection_key) is high
    abstract = policy("abstract", ["abstract"], utility=0.9, communication_cost=10)
    retain = policy("retain", ["retain"], utility=0.9, communication_cost=10)
    assert min([retain, abstract], key=msi_policy_selection_key) is abstract
