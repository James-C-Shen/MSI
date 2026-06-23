from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any


class Action(IntEnum):
    LOCAL = 0
    ABSTRACT = 1
    OBFUSCATE = 2
    CLOUD = 3

    @property
    def label(self) -> str:
        return self.name.title()


@dataclass
class InformationUnit:
    uid: str
    text: str
    category: str
    role: str | None = None
    sensitivity: float = 0.5
    task_dependency: float = 0.5
    rarity: float = 0.5
    start: int | None = None
    end: int | None = None
    abstract_text: str | None = None
    obfuscated_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProcessedUnit:
    uid: str
    original_text: str
    category: str
    action: Action
    exposed_value: str | None
    ell_dir: float = 0.0
    ell_rec: float = 0.0
    ell_sem: float = 0.0
    ell_inf: float = 0.0
    ell_total: float = 0.0
    sensitivity: float = 0.5
    task_dependency: float = 0.5
    rarity: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.label
        return payload


@dataclass
class Task:
    task_id: str
    task_type: str
    instruction: str
    domain: str | None = None
    utility_threshold: float = 0.8
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Policy:
    actions: dict[str, Action]

    def to_dict(self) -> dict[str, str]:
        return {uid: action.label for uid, action in self.actions.items()}


@dataclass
class CloudObservation:
    text: str
    processed_units: list[ProcessedUnit]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "processed_units": [unit.to_dict() for unit in self.processed_units],
            "metadata": dict(self.metadata),
        }


@dataclass
class ExposureBreakdown:
    direct_exposure: float
    avoidable_exposure: float
    joint_exposure: float
    metadata_exposure: float
    raw_score: float
    tie: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "direct_exposure": self.direct_exposure,
            "avoidable_exposure": self.avoidable_exposure,
            "joint_exposure": self.joint_exposure,
            "metadata_exposure": self.metadata_exposure,
            "raw_score": self.raw_score,
            "tie": self.tie,
            "TIE": self.tie,
            "details": self.details,
        }
        return payload


@dataclass
class InferenceResult:
    task: Task
    prompt: str
    units: list[InformationUnit]
    policy: Policy
    cloud_observation: CloudObservation
    exposure: ExposureBreakdown
    utility_pred: float
    cloud_output: str | None = None
    final_output: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "prompt": self.prompt,
            "units": [unit.to_dict() for unit in self.units],
            "policy": self.policy.to_dict(),
            "cloud_observation": self.cloud_observation.to_dict(),
            "exposure": self.exposure.to_dict(),
            "utility_pred": self.utility_pred,
            "cloud_output": self.cloud_output,
            "final_output": self.final_output,
        }

