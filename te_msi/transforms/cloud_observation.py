from __future__ import annotations

from te_msi.schemas import Action, CloudObservation, InformationUnit, Policy, ProcessedUnit, Task
from te_msi.exposure.unit_exposure import compute_unit_exposure
from te_msi.transforms.abstractor import RuleBasedAbstractor
from te_msi.transforms.obfuscator import RuleBasedObfuscator


class CloudObservationBuilder:
    def __init__(
        self,
        abstractor: RuleBasedAbstractor | None = None,
        obfuscator: RuleBasedObfuscator | None = None,
    ) -> None:
        self.abstractor = abstractor or RuleBasedAbstractor()
        self.obfuscator = obfuscator or RuleBasedObfuscator()

    def build(self, units: list[InformationUnit], task: Task, policy: Policy) -> CloudObservation:
        processed_units: list[ProcessedUnit] = []
        visible_parts: list[str] = []
        for unit in units:
            action = policy.actions[unit.uid]
            exposed_value = self._apply(unit, task, action)
            if exposed_value is not None:
                visible_parts.append(exposed_value)
            exposure = compute_unit_exposure(unit, action)
            processed_units.append(
                ProcessedUnit(
                    uid=unit.uid,
                    original_text=unit.text,
                    category=unit.category,
                    action=action,
                    exposed_value=exposed_value,
                    ell_dir=exposure["ell_dir"],
                    ell_rec=exposure["ell_rec"],
                    ell_sem=exposure["ell_sem"],
                    ell_inf=exposure["ell_inf"],
                    ell_total=exposure["ell_total"],
                    sensitivity=unit.sensitivity,
                    task_dependency=unit.task_dependency,
                    rarity=unit.rarity,
                )
            )
        return CloudObservation(text="; ".join(visible_parts), processed_units=processed_units)

    def _apply(self, unit: InformationUnit, task: Task, action: Action) -> str | None:
        if action == Action.LOCAL:
            return None
        if action == Action.ABSTRACT:
            return self.abstractor.transform(unit, task)
        if action == Action.OBFUSCATE:
            return self.obfuscator.transform(unit, task)
        if action == Action.CLOUD:
            return unit.text
        raise ValueError(action)
