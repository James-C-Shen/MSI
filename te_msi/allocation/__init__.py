"""TE-MSI Allocation module.

Action candidate generation, cloud observation construction,
exposure/utility estimation, and constrained action search.
"""

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import (
    ActionCandidate,
    AllocatedInformationUnit,
    AllocationPolicy,
    CloudObservation,
    ExposureEstimate,
    TEMSIPipelineResult,
    UtilityEstimate,
)
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import (
    BaseExposureEstimator,
    PlaceholderExposureEstimator,
)
from te_msi.allocation.utility_estimator import (
    BaseUtilityEstimator,
    PlaceholderUtilityEstimator,
)
from te_msi.allocation.searcher import (
    BaseConstrainedActionSearcher,
    BootstrapConstrainedActionSearcher,
)
from te_msi.allocation.transforms import (
    abstract_information_unit,
    obfuscate_information_unit,
)

__all__ = [
    # Actions
    "InformationAction",
    # Schemas
    "ActionCandidate",
    "AllocatedInformationUnit",
    "AllocationPolicy",
    "CloudObservation",
    "ExposureEstimate",
    "TEMSIPipelineResult",
    "UtilityEstimate",
    # Candidate generation
    "ActionCandidateGenerator",
    # Cloud observation
    "CloudObservationBuilder",
    # Exposure
    "BaseExposureEstimator",
    "PlaceholderExposureEstimator",
    # Utility
    "BaseUtilityEstimator",
    "PlaceholderUtilityEstimator",
    # Search
    "BaseConstrainedActionSearcher",
    "BootstrapConstrainedActionSearcher",
    # Transforms
    "abstract_information_unit",
    "obfuscate_information_unit",
]
