from __future__ import annotations

from te_msi.exposure.joint_exposure import compute_joint_exposure
from te_msi.exposure.unit_exposure import compute_unit_exposure
from te_msi.schemas import Action, ExposureBreakdown, InformationUnit, Policy, Task


class RuleBasedTIEEstimator:
    def compute(self, units: list[InformationUnit], task: Task, policy: Policy) -> ExposureBreakdown:
        unit_details = {}
        direct = 0.0
        raw = 0.0
        avoidable = 0.0
        for unit in units:
            action = policy.actions[unit.uid]
            exposure = compute_unit_exposure(unit, action)
            unit_details[unit.uid] = exposure | {"action": action.label}
            direct += unit.sensitivity * exposure["ell_dir"]
            raw += exposure["ell_total"]
            if unit.task_dependency < 0.5:
                avoidable += exposure["ell_total"]

        joint = compute_joint_exposure(units, policy)
        metadata = 0.01 * sum(1 for unit in units if policy.actions[unit.uid] != Action.LOCAL)
        tie = raw + joint + metadata
        return ExposureBreakdown(
            direct_exposure=round(direct, 6),
            avoidable_exposure=round(avoidable, 6),
            joint_exposure=round(joint, 6),
            metadata_exposure=round(metadata, 6),
            raw_score=round(raw, 6),
            tie=round(tie, 6),
            details={"unit_exposures": unit_details},
        )

