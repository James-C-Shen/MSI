from __future__ import annotations

from te_msi.schemas import Action, InformationUnit, Policy, Task
from te_msi.transforms.cloud_observation import CloudObservationBuilder


class BackwardMinimalityVerifier:
    downgrade_order = {
        Action.CLOUD: [Action.OBFUSCATE, Action.ABSTRACT, Action.LOCAL],
        Action.OBFUSCATE: [Action.ABSTRACT, Action.LOCAL],
        Action.ABSTRACT: [Action.LOCAL],
        Action.LOCAL: [],
    }

    def __init__(self, utility_estimator, tie_estimator) -> None:
        self.utility_estimator = utility_estimator
        self.tie_estimator = tie_estimator
        self.observation_builder = CloudObservationBuilder()

    def verify(self, units: list[InformationUnit], task: Task, policy: Policy) -> Policy:
        changed = True
        while changed:
            changed = False
            for unit in units:
                current = policy.actions[unit.uid]
                for lower_action in self.downgrade_order[current]:
                    trial = Policy(dict(policy.actions) | {unit.uid: lower_action})
                    if self._utility(units, task, trial) < task.utility_threshold:
                        continue
                    if self.tie_estimator.compute(units, task, trial).tie <= self.tie_estimator.compute(units, task, policy).tie:
                        policy = trial
                        changed = True
                        break
        return policy

    def _utility(self, units: list[InformationUnit], task: Task, policy: Policy) -> float:
        return self.utility_estimator.predict(task, self.observation_builder.build(units, task, policy))

