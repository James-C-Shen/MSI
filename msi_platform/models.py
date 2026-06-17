from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def _validate_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    utility_threshold: float = 0.75

    def __post_init__(self) -> None:
        _validate_probability("utility_threshold", self.utility_threshold)


@dataclass(frozen=True)
class InformationUnit:
    unit_id: str
    category: str
    text: str
    task_utility: float
    privacy_risk: float
    inference_risk: float = 0.0

    def __post_init__(self) -> None:
        _validate_probability("task_utility", self.task_utility)
        _validate_probability("privacy_risk", self.privacy_risk)
        _validate_probability("inference_risk", self.inference_risk)

    @property
    def exposure_cost(self) -> float:
        return self.privacy_risk + self.inference_risk

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["exposure_cost"] = self.exposure_cost
        return payload


@dataclass(frozen=True)
class TrainingExample:
    example_id: str
    task: TaskSpec
    prompt: str
    units: list[InformationUnit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "task": asdict(self.task),
            "prompt": self.prompt,
            "units": [unit.to_dict() for unit in self.units],
        }


@dataclass(frozen=True)
class ExperimentResult:
    example_id: str
    task: TaskSpec
    method: str
    uploaded_units: list[InformationUnit]
    policies: dict[str, str]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "task": asdict(self.task),
            "method": self.method,
            "uploaded_units": [unit.to_dict() for unit in self.uploaded_units],
            "policies": dict(self.policies),
            "metrics": dict(self.metrics),
        }
