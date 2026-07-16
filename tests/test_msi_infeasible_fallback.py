from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator
from te_msi.allocation.schemas import MSIStatus
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher
from tests.msi_test_helpers import ActionUtility, source_units


def test_infeasible_returns_fallback_not_msi():
    units = source_units(1)
    outcome = BootstrapConstrainedActionSearcher().search_outcome(
        {}, units, ActionCandidateGenerator().generate(units, {}),
        PlaceholderExposureEstimator(), ActionUtility(lambda state: 0.2), 0.8,
    )
    assert outcome.status is MSIStatus.INFEASIBLE
    assert outcome.msi_policy is None
    assert outcome.fallback_policy is not None
    assert outcome.selected_policy is outcome.fallback_policy
