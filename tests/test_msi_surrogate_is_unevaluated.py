from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator
from te_msi.allocation.schemas import MSIStatus
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher
from tests.msi_test_helpers import ActionUtility, source_units


def test_surrogate_score_cannot_establish_msi():
    units = source_units(1)
    outcome = BootstrapConstrainedActionSearcher().search_outcome(
        {}, units, ActionCandidateGenerator().generate(units, {}),
        PlaceholderExposureEstimator(), ActionUtility(lambda state: 1.0, end_task=False), 0.8,
    )
    assert outcome.status is MSIStatus.UNEVALUATED
    assert outcome.msi_policy is None
