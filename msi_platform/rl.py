from __future__ import annotations

import math
import random
from dataclasses import dataclass

from msi_platform.models import InformationUnit, TrainingExample


@dataclass(frozen=True)
class RewardConfig:
    exposure_weight: float = 0.8
    threshold_penalty: float = 2.0
    empty_selection_penalty: float = 0.2


class LinearPolicy:
    category_features = (
        "patient_identity",
        "medical_institution",
        "disease",
        "lab_indicator",
        "task_goal",
    )

    def __init__(self, seed: int = 0, weights: dict[str, float] | None = None) -> None:
        self.random = random.Random(seed)
        self.weights = weights or {
            "bias": 0.0,
            "task_utility": 0.0,
            "privacy_risk": 0.0,
            "inference_risk": 0.0,
            "exposure_cost": 0.0,
            **{f"category:{category}": 0.0 for category in self.category_features},
        }

    def probability(self, unit: InformationUnit) -> float:
        z = sum(self.weights.get(name, 0.0) * value for name, value in self.features(unit).items())
        return 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))

    def sample_actions(self, units: list[InformationUnit], rng: random.Random) -> list[int]:
        return [1 if rng.random() < self.probability(unit) else 0 for unit in units]

    def select(self, units: list[InformationUnit], threshold: float = 0.5) -> list[InformationUnit]:
        return [unit for unit in units if self.probability(unit) >= threshold]

    def features(self, unit: InformationUnit) -> dict[str, float]:
        features = {
            "bias": 1.0,
            "task_utility": unit.task_utility,
            "privacy_risk": unit.privacy_risk,
            "inference_risk": unit.inference_risk,
            "exposure_cost": unit.exposure_cost,
        }
        for category in self.category_features:
            features[f"category:{category}"] = 1.0 if unit.category == category else 0.0
        return features

    def to_dict(self) -> dict[str, float]:
        return dict(self.weights)


class PolicyGradientTrainer:
    def __init__(
        self,
        policy: LinearPolicy | None = None,
        reward_config: RewardConfig | None = None,
        learning_rate: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.policy = policy or LinearPolicy(seed=seed)
        self.reward_config = reward_config or RewardConfig()
        self.learning_rate = learning_rate
        self.rng = random.Random(seed)
        self.baseline = 0.0

    def train(self, examples: list[TrainingExample], epochs: int = 100) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for epoch in range(epochs):
            rewards: list[float] = []
            for example in examples:
                actions = self.policy.sample_actions(example.units, self.rng)
                selected = [unit for unit, action in zip(example.units, actions) if action]
                reward = self.reward(example, selected)
                rewards.append(reward)
                self._update(example.units, actions, reward)
            history.append(
                {
                    "epoch": float(epoch + 1),
                    "average_reward": sum(rewards) / len(rewards) if rewards else 0.0,
                }
            )
        return history

    def evaluate(self, examples: list[TrainingExample]) -> dict[str, float]:
        rewards = [self.reward(example, self.policy.select(example.units)) for example in examples]
        return {
            "average_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "num_examples": float(len(examples)),
        }

    def reward(self, example: TrainingExample, selected: list[InformationUnit]) -> float:
        utility = sum(unit.task_utility for unit in selected)
        exposure = sum(unit.exposure_cost for unit in selected)
        shortfall = max(0.0, example.task.utility_threshold - utility)
        empty_penalty = self.reward_config.empty_selection_penalty if not selected else 0.0
        return utility - self.reward_config.exposure_weight * exposure - self.reward_config.threshold_penalty * shortfall - empty_penalty

    def _update(self, units: list[InformationUnit], actions: list[int], reward: float) -> None:
        self.baseline = 0.9 * self.baseline + 0.1 * reward
        advantage = reward - self.baseline
        for unit, action in zip(units, actions):
            probability = self.policy.probability(unit)
            scale = self.learning_rate * advantage * (action - probability)
            for name, value in self.policy.features(unit).items():
                self.policy.weights[name] = self.policy.weights.get(name, 0.0) + scale * value

