from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from msi_platform.models import InformationUnit, TaskSpec

LOCAL = 0
ABSTRACT = 1
OBFUSCATE = 2
CLOUD = 3

ACTION_NAMES = {
    LOCAL: "local",
    ABSTRACT: "abstract",
    OBFUSCATE: "obfuscate",
    CLOUD: "cloud",
}


class CloudModel(Protocol):
    def generate(self, selected_prompt: str, task: TaskSpec) -> str:
        ...


@dataclass(frozen=True)
class RewardWeights:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.01


class EchoCloudModel:
    def generate(self, selected_prompt: str, task: TaskSpec) -> str:
        return selected_prompt


class InformationEnv:
    """MDP-style environment for task-driven information exposure control."""

    def __init__(
        self,
        information_units: list[InformationUnit],
        task: TaskSpec,
        cloud_model: CloudModel | None = None,
        utility_fn: Callable[[str, str], float] | None = None,
        ground_truth: str = "",
        reward_weights: RewardWeights | None = None,
    ) -> None:
        self.units = information_units
        self.task = task
        self.cloud = cloud_model or EchoCloudModel()
        self.utility_fn = utility_fn or self._default_utility
        self.ground_truth = ground_truth
        self.reward_weights = reward_weights or RewardWeights()
        self.current = 0
        self.selected: list[InformationUnit] = []
        self.actions: list[int] = []
        self.action_exposure: list[float] = []

    def reset(self) -> dict:
        self.current = 0
        self.selected = []
        self.actions = []
        self.action_exposure = []
        return self.get_state()

    def get_state(self) -> dict:
        return {
            "task": self.task,
            "selected": list(self.selected),
            "remaining": self.units[self.current :],
            "current_unit": self.units[self.current] if self.current < len(self.units) else None,
            "actions": [ACTION_NAMES[action] for action in self.actions],
        }

    def step(self, action: int) -> tuple[dict, float, bool, dict[str, float]]:
        if action not in ACTION_NAMES:
            raise ValueError(f"Unknown action: {action}")
        if self.current >= len(self.units):
            raise RuntimeError("Episode is already complete")

        info_unit = self.units[self.current]
        self.actions.append(action)
        transformed, exposure = self._apply_action(info_unit, action)
        if transformed is not None:
            self.selected.append(transformed)
        self.action_exposure.append(exposure)

        self.current += 1
        done = self.current >= len(self.units)
        reward_info = self._reward_info() if done else self._empty_reward_info()
        reward = self._reward(reward_info) if done else 0.0
        return self.get_state(), reward, done, reward_info

    def construct_upload_prompt(self) -> str:
        return " | ".join(unit.text for unit in self.selected)

    def abstract(self, info_unit: InformationUnit) -> str:
        mapping = {
            "beijing_union_hospital": "tertiary_hospital",
            "community_hospital": "primary_care_institution",
        }
        if info_unit.category == "medical_institution":
            return mapping.get(info_unit.text, "medical_institution")
        if info_unit.category == "patient_identity":
            return "patient"
        return info_unit.text

    def obfuscate(self, info_unit: InformationUnit) -> str:
        mapping = {
            "hiv": "immune_system_disease",
            "diabetes": "chronic_metabolic_disease",
            "hypertension": "chronic_cardiovascular_disease",
        }
        if info_unit.category == "disease":
            return mapping.get(info_unit.text.lower(), "disease")
        if info_unit.category == "lab_indicator":
            return "abnormal_lab_indicator"
        return self.abstract(info_unit)

    def _apply_action(self, info_unit: InformationUnit, action: int) -> tuple[InformationUnit | None, float]:
        if action == LOCAL:
            return None, 0.0
        if action == ABSTRACT:
            return self._copy_with_text(info_unit, self.abstract(info_unit)), 0.4 * info_unit.exposure_cost
        if action == OBFUSCATE:
            return self._copy_with_text(info_unit, self.obfuscate(info_unit)), 0.2 * info_unit.exposure_cost
        return info_unit, info_unit.exposure_cost

    def _reward_info(self) -> dict[str, float]:
        upload_prompt = self.construct_upload_prompt()
        response = self.cloud.generate(upload_prompt, self.task)
        utility = self.utility_fn(response, self.ground_truth)
        privacy = sum(self.action_exposure)
        communication = float(len(upload_prompt))
        return {
            "utility": utility,
            "privacy": privacy,
            "communication": communication,
            "num_uploaded": float(len(self.selected)),
        }

    def _reward(self, info: dict[str, float]) -> float:
        weights = self.reward_weights
        return (
            weights.alpha * info["utility"]
            - weights.beta * info["privacy"]
            - weights.gamma * info["communication"]
        )

    def _empty_reward_info(self) -> dict[str, float]:
        return {
            "utility": 0.0,
            "privacy": 0.0,
            "communication": 0.0,
            "num_uploaded": float(len(self.selected)),
        }

    def _default_utility(self, response: str, ground_truth: str) -> float:
        if not self.selected:
            return 0.0
        utility = sum(unit.task_utility for unit in self.selected)
        return min(1.0, utility)

    def _copy_with_text(self, info_unit: InformationUnit, text: str) -> InformationUnit:
        return InformationUnit(
            unit_id=info_unit.unit_id,
            category=info_unit.category,
            text=text,
            task_utility=info_unit.task_utility,
            privacy_risk=info_unit.privacy_risk,
            inference_risk=info_unit.inference_risk,
        )

