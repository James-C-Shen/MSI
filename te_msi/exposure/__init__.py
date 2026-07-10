"""Fast-TIE lightweight task-aware exposure surrogate."""

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator, combine_unit_exposure
from te_msi.exposure.schemas import ExposureResult, JointExposureRecord, UnitExposureFeatures

__all__ = [
    "ExposureResult",
    "FastTIEConfig",
    "FastTIEEstimator",
    "JointExposureRecord",
    "UnitExposureFeatures",
    "combine_unit_exposure",
]
