from __future__ import annotations

from dataclasses import dataclass

from te_msi.schemas import Action, InformationUnit, Policy, Task
from te_msi.transforms.cloud_observation import CloudObservationBuilder


@dataclass
class DisclosureConfig:
    max_steps: int = 20
    epsilon_gain: float = 1.0e-8


class ProgressiveDisclosure:
    action_order = [Action.LOCAL, Action.ABSTRACT, Action.OBFUSCATE, Action.CLOUD]

    def __init__(self, utility_estimator, tie_estimator, cfg: DisclosureConfig | None = None) -> None:
        self.utility_estimator = utility_estimator
        self.tie_estimator = tie_estimator
        self.cfg = cfg or DisclosureConfig()
        self.observation_builder = CloudObservationBuilder()

    def run(self, units: list[InformationUnit], task: Task, initial_policy: Policy | None = None) -> Policy:
        policy = initial_policy or Policy({unit.uid: Action.LOCAL for unit in units})
        for _ in range(self.cfg.max_steps):
            if self._utility(units, task, policy) >= task.utility_threshold:
                break
            transition = self._best_transition(units, task, policy)
            if transition is None:
                break
            uid, action = transition
            policy.actions[uid] = action
        return policy

    def _best_transition(self, units: list[InformationUnit], task: Task, policy: Policy) -> tuple[str, Action] | None:
        base_utility = self._utility(units, task, policy)
        base_tie = self.tie_estimator.compute(units, task, policy).tie
        best: tuple[float, str, Action] | None = None
        for unit in units:
            current = policy.actions[unit.uid]
            for action in self._higher_actions(current):
                trial = Policy(dict(policy.actions) | {unit.uid: action})
                delta_u = self._utility(units, task, trial) - base_utility
                delta_e = self.tie_estimator.compute(units, task, trial).tie - base_tie
                gain = delta_u / (delta_e + self.cfg.epsilon_gain)
                if delta_u <= 0:
                    continue
                candidate = (gain, unit.uid, action)
                if best is None or candidate > best:
                    best = candidate
        return None if best is None else (best[1], best[2])

    def _higher_actions(self, current: Action) -> list[Action]:
        index = self.action_order.index(current)
        return self.action_order[index + 1 :]

    def _utility(self, units: list[InformationUnit], task: Task, policy: Policy) -> float:
        observation = self.observation_builder.build(units, task, policy)
        return self.utility_estimator.predict(task, observation)

