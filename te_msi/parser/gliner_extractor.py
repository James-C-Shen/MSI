from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Protocol
import warnings

from te_msi.categories import normalize_category_token, normalize_semantic_category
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

# Provider-specific mapping only. Values still cross the public category
# normalizer below; this table is not a second canonical vocabulary.
GLINER_CATEGORY_MAP = {
    normalize_category_token(label): normalize_semantic_category(label)
    for label in DEFAULT_IU_LABELS
}

# Structural spans are derived deterministically or by the semantic parser.
# Asking an entity model for these labels tends to produce paragraph-sized
# spans that overlap the actual entities and cannot be transformed safely.
DEFAULT_GLINER_ENTITY_LABELS = [
    label for label in DEFAULT_IU_LABELS
    if label not in {"task goal", "document content"}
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
    labels: list[str] = field(default_factory=lambda: list(DEFAULT_GLINER_ENTITY_LABELS))
    threshold: float = 0.45
    label_thresholds: dict[str, float] = field(default_factory=dict)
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
        candidate_threshold = min([self.threshold, *self.label_thresholds.values()]) if self.label_thresholds else self.threshold
        entities = model.predict_entities(prompt, self.labels, threshold=candidate_threshold)
        return [
            entity for entity in entities
            if float(entity.get("score", 1.0)) >= self.threshold_for_label(str(entity.get("label", "")))
        ]

    def threshold_for_label(self, label: str) -> float:
        provider_token = normalize_category_token(label)
        canonical = normalize_semantic_category(GLINER_CATEGORY_MAP.get(provider_token, provider_token))
        if canonical in self.label_thresholds:
            return float(self.label_thresholds[canonical])
        if provider_token in self.label_thresholds:
            return float(self.label_thresholds[provider_token])
        return float(self.threshold)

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
            provider_label = GLINER_CATEGORY_MAP.get(normalize_category_token(label), label)
            label = normalize_semantic_category(provider_label, text=text)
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
        seen_spans: set[tuple[int, int, str]] = set()
        occupied: list[tuple[int, int]] = []
        for start, end, label, text in sorted(entities, key=lambda item: (item[0], -(item[1] - item[0]))):
            key = (start, end, label)
            if key in seen_spans:
                continue
            if start >= 0 and end >= 0 and any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            result.append((start, end, label, text))
            seen_spans.add(key)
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
            if existing.raw_content.lower() != text:
                continue
            if self._has_spans(unit, existing) and (
                unit.start != existing.start or unit.end != existing.end
            ):
                continue
            merged[index] = unit
            return True
        return False

    def _is_unit_covered(self, unit: InformationUnit, merged: list[InformationUnit]) -> bool:
        text = unit.raw_content.lower()
        for existing in merged:
            existing_text = existing.raw_content.lower()
            if text == existing_text:
                if not self._has_spans(unit, existing) or (
                    unit.start == existing.start and unit.end == existing.end
                ):
                    return True
                continue
            if (text in existing_text or existing_text in text) and self._overlaps(unit, existing):
                return True
            if self._overlaps(unit, existing):
                return True
        return False

    def _has_spans(self, left: InformationUnit, right: InformationUnit) -> bool:
        return all(value is not None for value in (left.start, left.end, right.start, right.end))

    def _overlaps(self, left: InformationUnit, right: InformationUnit) -> bool:
        if left.start is None or left.end is None or right.start is None or right.end is None:
            return False
        return not (left.end <= right.start or left.start >= right.end)

    def _is_low_quality_entity(self, text: str, label: str) -> bool:
        normalized_label = normalize_category_token(label)
        if normalized_label in {"task_goal", "document_content"}:
            return True
        if normalized_label in {"person", "legal_party"}:
            if any(token in text for token in ("有", "希望", "收入", "资金", "存款", "房贷", "请", "给出")):
                return True
            if len(text) > 8 and any("\u4e00" <= char <= "\u9fff" for char in text):
                return True
            if text.isascii() and not self._is_likely_person_name(text):
                return True
        if normalized_label in {"medical_institution", "healthcare_institution"}:
            lowered = text.lower()
            provider_roles = {
                "doctor", "emergency medical technicians", "general practitioner",
                "gynecologist", "hematologist", "hepatologist", "nurse",
                "paramedics", "pediatrician", "physician", "practitioner",
                "primary care provider", "primary care physician",
            }
            if lowered in provider_roles:
                return True
        return False

    @staticmethod
    def _is_likely_person_name(text: str) -> bool:
        if re.search(r"\d|\byear[- ]old\b", text, re.IGNORECASE):
            return False
        tokens = re.findall(r"[A-Za-z][A-Za-z'’\-]*", text)
        if not tokens or len(tokens) > 4:
            return False
        rejected = {
            "a", "an", "the", "he", "her", "hers", "him", "his", "i",
            "patient", "patients", "person", "people", "she", "their", "them",
            "they", "we", "you", "boy", "girl", "man", "male", "woman", "female",
            "baby", "infant", "mother", "father", "parent", "parents", "son",
            "daughter", "sister", "brother", "aunt", "uncle", "cousin", "wife",
            "husband", "grandmother", "grandfather", "physician", "doctor", "nurse",
            "provider", "practitioner", "teacher", "refugee", "primigravid",
        }
        meaningful = [token for token in tokens if token.lower() not in {"a", "an", "the"}]
        if not meaningful or any(token.lower() in rejected for token in meaningful):
            return False
        return all(token[0].isupper() for token in meaningful)
