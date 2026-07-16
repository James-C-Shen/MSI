from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.schemas import MSIStatus
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher
from tests.msi_test_helpers import ActionExposure, ActionUtility, source_units


def test_truncated_enumeration_with_feasible_state_is_approximate():
    units = source_units(2)
    candidates = ActionCandidateGenerator().generate(units, {})
    outcome = OperationalizePriorityQueueSearcher().exhaustive_search_outcome(
        {}, units, candidates, ActionExposure(lambda state: 0.2),
        ActionUtility(lambda state: 1.0), 0.8, max_states=2,
    )
    assert outcome.status is MSIStatus.APPROXIMATE
    assert outcome.search_complete is False
    assert outcome.optimality_guarantee is False
