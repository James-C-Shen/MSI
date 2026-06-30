from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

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
    model: GLiNERModel | None = None
    fallback_parser: RuleInformationParser = field(default_factory=RuleInformationParser)

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        try:
            entities = self._predict(prompt)
        except Exception:
            return self.fallback_parser.parse(prompt, task)

        units = self._entities_to_units(entities)
        return units or self.fallback_parser.parse(prompt, task)

    def _predict(self, prompt: str) -> list[dict[str, Any]]:
        model = self.model or self._load_model()
        return model.predict_entities(prompt, self.labels, threshold=self.threshold)

    def _load_model(self) -> GLiNERModel:
        from gliner import GLiNER

        self.model = GLiNER.from_pretrained(self.model_name)
        return self.model

    def _entities_to_units(self, entities: list[dict[str, Any]]) -> list[InformationUnit]:
        normalized: list[tuple[int, int, str, str]] = []
        for entity in entities:
            text = str(entity.get("text", "")).strip()
            label = str(entity.get("label", "")).strip()
            if not text or not label:
                continue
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
