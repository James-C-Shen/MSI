from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator
from te_msi.allocation.schemas import MSIStatus
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher
from te_msi.allocation.utility_estimator import PlaceholderUtilityEstimator
from tests.msi_test_helpers import source_units


def test_placeholder_score_cannot_establish_msi():
    units = source_units(1)
    outcome = BootstrapConstrainedActionSearcher().search_outcome(
        {}, units, ActionCandidateGenerator().generate(units, {}),
        PlaceholderExposureEstimator(), PlaceholderUtilityEstimator(), 0.8,
    )
    assert outcome.status is MSIStatus.UNEVALUATED
    assert outcome.msi_policy is None
