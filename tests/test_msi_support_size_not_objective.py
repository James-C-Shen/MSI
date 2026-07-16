from te_msi.allocation.searcher import msi_policy_selection_key
from tests.msi_test_helpers import policy


def test_tie_precedes_support_size():
    smaller = policy("smaller", ["retain", "local"], exposure=0.6, utility=0.9)
    lower_tie = policy("lower-tie", ["abstract", "obfuscate"], exposure=0.3, utility=0.85)
    assert min([smaller, lower_tie], key=msi_policy_selection_key) is lower_tie
