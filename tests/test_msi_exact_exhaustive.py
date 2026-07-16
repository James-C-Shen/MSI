from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.schemas import MSIStatus
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher
from tests.msi_test_helpers import ActionExposure, ActionUtility, source_units


def test_complete_two_unit_action_space_is_exact():
    units = source_units(2)
    candidates = ActionCandidateGenerator().generate(units, {})
    outcome = OperationalizePriorityQueueSearcher().exhaustive_search_outcome(
        {}, units, candidates,
        ActionExposure(lambda state: sum(action != "local" for action in state) + (0.1 if "retain" in state else 0.0)),
        ActionUtility(lambda state: 1.0 if "retain" in state else 0.0),
        0.8, max_states=16,
    )
    assert outcome.evaluated_states == 16
    assert outcome.status is MSIStatus.EXACT
    assert outcome.search_complete is True
    assert outcome.optimality_guarantee is True
