from __future__ import annotations

import random
from collections import defaultdict

from msi_platform.environment import ABSTRACT, CLOUD, LOCAL, OBFUSCATE, EchoCloudModel, InformationEnv
from msi_platform.models import InformationUnit, TrainingExample

ACTIONS = (LOCAL, ABSTRACT, OBFUSCATE, CLOUD)


class TabularMDPTrainer:
    """Small Q-learning baseline over the paper-style four-action MDP."""

    def __init__(
        self,
        learning_rate: float = 0.2,
        discount: float = 0.95,
        epsilon: float = 0.2,
        seed: int = 0,
    ) -> None:
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q: dict[tuple[str, int], dict[int, float]] = defaultdict(lambda: {action: 0.0 for action in ACTIONS})

    def train(self, examples: list[TrainingExample], episodes: int = 200) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for episode in range(episodes):
            rewards = []
            for example in examples:
                reward = self._run_episode(example, explore=True)
                rewards.append(reward)
            history.append(
                {
                    "episode": float(episode + 1),
                    "average_reward": sum(rewards) / len(rewards) if rewards else 0.0,
                }
            )
        return history

    def evaluate(self, examples: list[TrainingExample]) -> dict[str, float]:
        rewards = [self._run_episode(example, explore=False, update=False) for example in examples]
        return {
            "average_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "num_examples": float(len(examples)),
        }

    def policy_actions(self, example: TrainingExample) -> dict[str, int]:
        return {unit.unit_id: self._best_action(self._state_key(unit)) for unit in example.units}

    def _run_episode(self, example: TrainingExample, explore: bool, update: bool = True) -> float:
        env = InformationEnv(example.units, example.task, EchoCloudModel())
        env.reset()
        transitions: list[tuple[tuple[str, int], int]] = []
        done = False
        final_reward = 0.0

        while not done:
            current = env.get_state()["current_unit"]
            state_key = self._state_key(current)
            action = self._choose_action(state_key, explore)
            _, reward, done, _ = env.step(action)
            transitions.append((state_key, action))
            final_reward = reward

        if update:
            for state_key, action in transitions:
                old = self.q[state_key][action]
                self.q[state_key][action] = old + self.learning_rate * (final_reward - old)
        return final_reward

    def _choose_action(self, state_key: tuple[str, int], explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(ACTIONS)
        return self._best_action(state_key)

    def _best_action(self, state_key: tuple[str, int]) -> int:
        action_values = self.q[state_key]
        return max(ACTIONS, key=lambda action: (action_values[action], -action))

    def _state_key(self, unit: InformationUnit) -> tuple[str, int]:
        if unit.privacy_risk >= 0.85:
            risk_bucket = 3
        elif unit.privacy_risk >= 0.5:
            risk_bucket = 2
        elif unit.privacy_risk >= 0.2:
            risk_bucket = 1
        else:
            risk_bucket = 0
        return unit.category, risk_bucket

