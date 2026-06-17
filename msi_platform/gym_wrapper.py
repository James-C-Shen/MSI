from __future__ import annotations

from typing import Any

import numpy as np

from msi_platform.environment import ABSTRACT, CLOUD, LOCAL, OBFUSCATE, InformationEnv
from msi_platform.models import InformationUnit, TaskSpec

try:
    import gymnasium as gym
    from gymnasium import spaces

    GYMNASIUM_AVAILABLE = True
except ImportError:  # pragma: no cover
    gym = None
    spaces = None
    GYMNASIUM_AVAILABLE = False


CATEGORY_ORDER = (
    "patient_identity",
    "medical_institution",
    "disease",
    "lab_indicator",
    "task_goal",
)


class ObservationEncoder:
    """Encode InformationEnv state for Stable-Baselines3 MultiInputPolicy."""

    unit_dim = 4 + len(CATEGORY_ORDER)

    def __init__(self, max_units: int = 32) -> None:
        self.max_units = max_units

    def encode(self, state: dict[str, Any]) -> dict[str, np.ndarray]:
        selected = state["selected"]
        remaining = state["remaining"]
        actions = state["actions"]
        current_unit = state.get("current_unit")
        task = state["task"]
        return {
            "task": np.array(
                [
                    float(task.utility_threshold),
                    min(len(selected), self.max_units) / self.max_units,
                    min(len(remaining), self.max_units) / self.max_units,
                ],
                dtype=np.float32,
            ),
            "current_unit": self.encode_unit(current_unit),
            "selected": self.encode_unit_sequence(selected),
            "remaining": self.encode_unit_sequence(remaining),
            "action_history": self.encode_actions(actions),
        }

    def encode_unit_sequence(self, units: list[InformationUnit]) -> np.ndarray:
        matrix = np.zeros((self.max_units, self.unit_dim), dtype=np.float32)
        for index, unit in enumerate(units[: self.max_units]):
            matrix[index] = self.encode_unit(unit)
        return matrix

    def encode_unit(self, unit: InformationUnit | None) -> np.ndarray:
        vector = np.zeros((self.unit_dim,), dtype=np.float32)
        if unit is None:
            return vector
        vector[0] = unit.task_utility
        vector[1] = unit.privacy_risk
        vector[2] = unit.inference_risk
        vector[3] = unit.exposure_cost
        for index, category in enumerate(CATEGORY_ORDER, start=4):
            vector[index] = 1.0 if unit.category == category else 0.0
        return vector

    def encode_actions(self, actions: list[str]) -> np.ndarray:
        values = np.zeros((self.max_units,), dtype=np.float32)
        action_to_value = {
            "local": float(LOCAL + 1),
            "abstract": float(ABSTRACT + 1),
            "obfuscate": float(OBFUSCATE + 1),
            "cloud": float(CLOUD + 1),
        }
        for index, action in enumerate(actions[: self.max_units]):
            values[index] = action_to_value[action]
        return values

    def observation_space(self):
        if not GYMNASIUM_AVAILABLE:
            raise RuntimeError("gymnasium is required to build an observation space")
        return spaces.Dict(
            {
                "task": spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32),
                "current_unit": spaces.Box(low=0.0, high=1.0, shape=(self.unit_dim,), dtype=np.float32),
                "selected": spaces.Box(low=0.0, high=1.0, shape=(self.max_units, self.unit_dim), dtype=np.float32),
                "remaining": spaces.Box(low=0.0, high=1.0, shape=(self.max_units, self.unit_dim), dtype=np.float32),
                "action_history": spaces.Box(low=0.0, high=4.0, shape=(self.max_units,), dtype=np.float32),
            }
        )


class InformationGymEnv(gym.Env if GYMNASIUM_AVAILABLE else object):
    """Gymnasium adapter for InformationEnv."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        information_units: list[InformationUnit],
        task: TaskSpec,
        max_units: int = 32,
        **env_kwargs,
    ) -> None:
        if not GYMNASIUM_AVAILABLE:
            raise RuntimeError("gymnasium is required to instantiate InformationGymEnv")
        self.base_env = InformationEnv(information_units, task, **env_kwargs)
        self.encoder = ObservationEncoder(max_units=max_units)
        self.action_space = spaces.Discrete(4)
        self.observation_space = self.encoder.observation_space()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        state = self.base_env.reset()
        return self.encoder.encode(state), {}

    def step(self, action: int):
        state, reward, done, info = self.base_env.step(int(action))
        observation = self.encoder.encode(state)
        terminated = done
        truncated = False
        return observation, reward, terminated, truncated, info

