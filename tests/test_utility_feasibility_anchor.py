from tests.test_operationalize_action_searcher import AnchorUtility, _anchor_search


def test_all_retain_anchor_is_diagnostic_not_msi_selection():
    policy = _anchor_search(AnchorUtility(0.9), enabled=True)
    assert policy.metadata["constraint_feasible_under_all_retain"] is True
    assert policy.metadata["final_action_map"] == {"I1": "abstract"}
    assert policy.metadata["optimality_guarantee"] is False
