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
    sensitivity: float = 0.0
    task_dependency: float = 0.0
    rarity: float = 0.5
    start: int | None = None
    end: int | None = None
    abstract_text: str | None = None
    obfuscated_text: str | None = None
    processing_utility: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_content(self) -> str:
        return self.text

    @raw_content.setter
    def raw_content(self, value: str) -> None:
        self.text = value

    @property
    def semantic_category(self) -> str:
        return self.category

    @semantic_category.setter
    def semantic_category(self, value: str) -> None:
        self.category = value

    @property
    def privacy_risk(self) -> float:
        return self.sensitivity

    @privacy_risk.setter
    def privacy_risk(self, value: float) -> None:
        self.sensitivity = value

    @property
    def sensitive(self) -> float:
        return self.sensitivity

    @sensitive.setter
    def sensitive(self, value: float) -> None:
        self.sensitivity = value

    @property
    def dependency(self) -> float:
        return self.task_dependency

    @dependency.setter
    def dependency(self, value: float) -> None:
        self.task_dependency = value

    @property
    def x_i(self) -> str:
        return self.raw_content

    @x_i.setter
    def x_i(self, value: str) -> None:
        self.raw_content = value

    @property
    def c_i(self) -> str:
        return self.semantic_category

    @c_i.setter
    def c_i(self, value: str) -> None:
        self.semantic_category = value

    @property
    def r_i(self) -> float:
        return self.privacy_risk

    @r_i.setter
    def r_i(self, value: float) -> None:
        self.privacy_risk = value

    @property
    def d_i(self) -> float:
        return self.task_dependency

    @d_i.setter
    def d_i(self, value: float) -> None:
        self.task_dependency = value

    @property
    def u_i(self) -> dict[str, float]:
        return self.processing_utility

    @u_i.setter
    def u_i(self, value: dict[str, float]) -> None:
        self.processing_utility = value

    def to_dict(self) -> dict[str, Any]:
        sources = self.metadata.get("source", [])
        if isinstance(sources, str):
            sources = [sources]
        return {
            "id": self.uid,
            "raw_content": self.raw_content,
            "span": [self.start, self.end] if self.start is not None and self.end is not None else None,
            "semantic_category": self.semantic_category,
            "role": self.role,
            "privacy_risk": self.privacy_risk,
            "task_dependency": self.task_dependency,
            "source": sources,
        }

    def with_normalized_category(
        self,
        *,
        domain: str | None = None,
        task_type: str | None = None,
        strict: bool = False,
    ) -> InformationUnit:
        """Return a normalized copy while preserving the dataclass interface."""

        from te_msi.categories import normalize_information_unit_category

        return normalize_information_unit_category(
            self,
            domain=domain,
            task_type=task_type,
            strict=strict,
            copy_unit=True,
        )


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
