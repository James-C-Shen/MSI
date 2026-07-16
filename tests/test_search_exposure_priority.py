from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher
from tests.msi_test_helpers import ActionExposure, ActionUtility, source_units


def test_priority_search_final_selection_uses_measured_tie():
    units = source_units(1)
    exposure = {"local": 0.8, "obfuscate": 0.5, "abstract": 0.2, "retain": 0.4}
    outcome = OperationalizePriorityQueueSearcher(
        max_evaluations=None, candidate_top_k=3, neighbor_mode="all_actions",
    ).search_outcome(
        {}, units, ActionCandidateGenerator().generate(units, {}),
        ActionExposure(lambda state: exposure[state[0]]),
        ActionUtility(lambda state: 1.0 if state[0] != "local" else 0.0), 0.8,
    )
    assert outcome.msi_policy is not None
    assert outcome.msi_policy.exposure.total_exposure == 0.2
