from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
import warnings

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import InformationUnit, Task


DEFAULT_GLINER_MODEL = "urchade/gliner_multi-v2.1"

DEFAULT_IU_LABELS = [
    "person",
    "age",
    "date",
    "time period",
    "location",
    "organization",
    "medical institution",
    "disease",
    "symptom",
    "lab result",
    "medication",
    "income",
    "debt",
    "asset",
    "investment goal",
    "risk preference",
    "legal party",
    "legal event",
    "contract",
    "consumer product",
    "consumer complaint",
    "travel destination",
    "budget",
    "task goal",
    "document content",
]

GLINER_CATEGORY_MAP = {
    "person": "person_name",
    "time period": "duration",
    "medical institution": "hospital",
    "lab result": "lab_result",
    "risk preference": "risk_preference",
    "investment goal": "investment_goal",
    "legal party": "legal_party",
    "legal event": "legal_event",
    "consumer product": "consumer_product",
    "consumer complaint": "consumer_complaint",
    "travel destination": "location",
    "task goal": "task_goal",
    "document content": "content",
}


class GLiNERModel(Protocol):
    def predict_entities(self, text: str, labels: list[str], threshold: float = 0.5) -> list[dict[str, Any]]:
        ...


@dataclass
class GLiNERCandidateExtractor:
    """Open-category NER candidate extractor for Information Unit parsing.

    GLiNER is loaded lazily so tests and rule-only runs do not require the optional
    dependency. If GLiNER is unavailable, the extractor falls back to the rule parser.
    """

    model_name: str = DEFAULT_GLINER_MODEL
    labels: list[str] = field(default_factory=lambda: list(DEFAULT_IU_LABELS))
    threshold: float = 0.45
    device: str = "auto"
    model: GLiNERModel | None = None
    fallback_parser: RuleInformationParser = field(default_factory=RuleInformationParser)
    include_fallback: bool = True
    enabled: bool = True
    local_files_only: bool = True

    def preload(self) -> None:
        if not self.enabled:
            return
        if self.model is None:
            self._load_model()
        self._move_model_to_device()

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        rule_units = self.fallback_parser.parse(prompt, task) if self.include_fallback else []
        if not self.enabled:
            return rule_units
        try:
            entities = self._predict(prompt)
        except Exception:
            self.enabled = False
            return rule_units

        units = self._entities_to_units(entities)
        return self._merge_units(rule_units, units)

    def _predict(self, prompt: str) -> list[dict[str, Any]]:
        model = self.model or self._load_model()
        return model.predict_entities(prompt, self.labels, threshold=self.threshold)

    def _load_model(self) -> GLiNERModel:
        from gliner import GLiNER

        try:
            try:
                self.model = GLiNER.from_pretrained(self.model_name, local_files_only=self.local_files_only)
            except TypeError:
                self.model = GLiNER.from_pretrained(self.model_name)
            self._move_model_to_device()
            return self.model
        except Exception as exc:
            self.enabled = False
            self.model = None
            warnings.warn(
                f"GLiNER load failed, fallback to regex/template only: {exc}",
                RuntimeWarning,
            )
            raise

    def _move_model_to_device(self) -> None:
        if self.model is None or not hasattr(self.model, "to"):
            return
        device = self._resolve_device()
        if device != "cpu":
            self.model.to(device)

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _entities_to_units(self, entities: list[dict[str, Any]]) -> list[InformationUnit]:
        normalized: list[tuple[int, int, str, str]] = []
        for entity in entities:
            text = str(entity.get("text", "")).strip()
            label = str(entity.get("label", "")).strip()
            if not text or not label:
                continue
            if self._is_low_quality_entity(text, label):
                continue
            label = GLINER_CATEGORY_MAP.get(label.lower(), label.lower().replace(" ", "_"))
            start = int(entity.get("start", -1))
            end = int(entity.get("end", start + len(text) if start >= 0 else -1))
            normalized.append((start, end, label, text))

        deduped = self._dedupe(normalized)
        return [
            InformationUnit(
                uid=f"I{index + 1}",
                text=text,
                category=label,
                start=start if start >= 0 else None,
                end=end if end >= 0 else None,
                sensitivity=0.0,
                task_dependency=0.0,
                metadata={"source": "gliner"},
            )
            for index, (start, end, label, text) in enumerate(deduped)
        ]

    def _dedupe(self, entities: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        result: list[tuple[int, int, str, str]] = []
        seen_text: set[str] = set()
        occupied: list[tuple[int, int]] = []
        for start, end, label, text in sorted(entities, key=lambda item: (item[0], -(item[1] - item[0]))):
            key = text.lower()
            if key in seen_text:
                continue
            if start >= 0 and end >= 0 and any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            result.append((start, end, label, text))
            seen_text.add(key)
            if start >= 0 and end >= 0:
                occupied.append((start, end))
        return result

    def _merge_units(self, rule_units: list[InformationUnit], gliner_units: list[InformationUnit]) -> list[InformationUnit]:
        merged: list[InformationUnit] = []
        for unit in rule_units:
            unit.metadata["source"] = "regex"
            if self._is_unit_covered(unit, merged):
                continue
            merged.append(unit)

        for unit in gliner_units:
            replaced = self._replace_exact_match(unit, merged)
            if replaced or self._is_unit_covered(unit, merged):
                continue
            merged.append(unit)

        merged.sort(key=lambda unit: unit.start if unit.start is not None else 10**9)
        for index, unit in enumerate(merged, start=1):
            unit.uid = f"I{index}"
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
        return merged

    def _replace_exact_match(self, unit: InformationUnit, merged: list[InformationUnit]) -> bool:
        text = unit.raw_content.lower()
        for index, existing in enumerate(merged):
            if existing.raw_content.lower() == text:
                merged[index] = unit
                return True
        return False

    def _is_unit_covered(self, unit: InformationUnit, merged: list[InformationUnit]) -> bool:
        text = unit.raw_content.lower()
        for existing in merged:
            existing_text = existing.raw_content.lower()
            if text == existing_text:
                return True
            if text in existing_text or existing_text in text:
                return True
            if self._overlaps(unit, existing):
                return True
        return False

    def _overlaps(self, left: InformationUnit, right: InformationUnit) -> bool:
        if left.start is None or left.end is None or right.start is None or right.end is None:
            return False
        return not (left.end <= right.start or left.start >= right.end)

    def _is_low_quality_entity(self, text: str, label: str) -> bool:
        normalized_label = label.lower()
        if normalized_label in {"person", "legal party"}:
            if any(token in text for token in ("有", "希望", "收入", "资金", "存款", "房贷", "请", "给出")):
                return True
            if len(text) > 8 and any("\u4e00" <= char <= "\u9fff" for char in text):
                return True
        return False
