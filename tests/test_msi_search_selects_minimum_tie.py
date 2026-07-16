from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.schemas import MSIStatus
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher
from tests.msi_test_helpers import ActionExposure, ActionUtility, source_units


def test_search_selects_minimum_tie_among_evaluated_feasible_states():
    units = source_units(1)
    scores = {"local": 0.9, "obfuscate": 0.4, "abstract": 0.25, "retain": 0.3}
    utilities = {"local": 0.0, "obfuscate": 0.9, "abstract": 0.82, "retain": 0.95}
    outcome = OperationalizePriorityQueueSearcher(
        max_evaluations=None, candidate_top_k=3, neighbor_mode="all_actions",
    ).search_outcome(
        {}, units, ActionCandidateGenerator().generate(units, {}),
        ActionExposure(lambda state: scores[state[0]]),
        ActionUtility(lambda state: utilities[state[0]]), 0.8,
    )
    assert outcome.status is MSIStatus.APPROXIMATE
    assert outcome.msi_policy is not None
    assert outcome.msi_policy.allocated_units[0].action.value == "abstract"
    assert outcome.msi_policy.exposure.total_exposure == 0.25
