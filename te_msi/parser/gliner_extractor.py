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
    window_tokens: int = 320
    window_overlap_tokens: int = 48
    last_prediction_metadata: dict[str, Any] = field(default_factory=dict, init=False)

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

        units = self._entities_to_units(entities, prompt=prompt, task=task)
        return self._merge_units(rule_units, units)

    def _predict(self, prompt: str) -> list[dict[str, Any]]:
        model = self.model or self._load_model()
        candidate_threshold = min([self.threshold, *self.label_thresholds.values()]) if self.label_thresholds else self.threshold
        windows = self._prediction_windows(prompt)
        entities: list[dict[str, Any]] = []
        for window_index, (offset, window_text) in enumerate(windows):
            predicted = model.predict_entities(
                window_text,
                self.labels,
                threshold=candidate_threshold,
            )
            for entity in predicted:
                adjusted = dict(entity)
                aligned = self._align_entity_span(window_text, adjusted)
                if aligned is None:
                    continue
                local_start, local_end = aligned
                adjusted["start"] = offset + local_start
                adjusted["end"] = offset + local_end
                adjusted["text"] = prompt[offset + local_start:offset + local_end]
                adjusted["window_index"] = window_index
                entities.append(adjusted)
        # Overlapping windows intentionally rediscover boundary entities. Keep
        # the strongest prediction for each exact span/category.
        deduped: dict[tuple[int, int, str], dict[str, Any]] = {}
        for entity in entities:
            key = (
                int(entity["start"]),
                int(entity["end"]),
                normalize_category_token(str(entity.get("label", ""))),
            )
            current = deduped.get(key)
            if current is None or float(entity.get("score", 0.0)) > float(current.get("score", 0.0)):
                deduped[key] = entity
        self.last_prediction_metadata = {
            "window_count": len(windows),
            "window_tokens": self.window_tokens,
            "window_overlap_tokens": self.window_overlap_tokens,
            "windowed": len(windows) > 1,
            "raw_prediction_count": len(entities),
            "deduplicated_prediction_count": len(deduped),
        }
        return [
            entity for entity in deduped.values()
            if float(entity.get("score", 1.0)) >= self.threshold_for_label(str(entity.get("label", "")))
        ]

    @staticmethod
    def _align_entity_span(
        text: str,
        entity: dict[str, Any],
    ) -> tuple[int, int] | None:
        start = int(entity.get("start", -1))
        end = int(entity.get("end", -1))
        expected = str(entity.get("text", ""))
        if 0 <= start < end <= len(text):
            observed = text[start:end]
            if observed == expected:
                return start, end
            if observed.strip() == expected.strip() and expected.strip():
                left_trim = len(observed) - len(observed.lstrip())
                return start + left_trim, start + left_trim + len(expected.strip())
        if not expected:
            return None
        # Provider versions and test doubles occasionally report token-based
        # offsets that are a few characters away from the literal. Repair only
        # a unique nearby occurrence; ambiguous matches are rejected.
        search_start = max(0, start - 16) if start >= 0 else 0
        search_end = min(len(text), max(end, start) + len(expected) + 16) if start >= 0 else len(text)
        matches = [match.start() for match in re.finditer(re.escape(expected), text[search_start:search_end])]
        if len(matches) != 1:
            return None
        repaired_start = search_start + matches[0]
        return repaired_start, repaired_start + len(expected)

    def _prediction_windows(self, prompt: str) -> list[tuple[int, str]]:
        if self.window_tokens < 2:
            raise ValueError("window_tokens must be at least 2")
        if not 0 <= self.window_overlap_tokens < self.window_tokens:
            raise ValueError("window_overlap_tokens must be in [0, window_tokens)")
        # This mirrors GLiNER's WhitespaceTokenSplitter pattern, so every
        # model call remains below its configured 384-token input limit.
        tokens = list(re.finditer(r"\w+(?:[-_]\w+)*|\S", prompt))
        if len(tokens) <= self.window_tokens:
            return [(0, prompt)]
        windows: list[tuple[int, str]] = []
        step = self.window_tokens - self.window_overlap_tokens
        for token_start in range(0, len(tokens), step):
            token_end = min(token_start + self.window_tokens, len(tokens))
            char_start = tokens[token_start].start()
            char_end = tokens[token_end - 1].end()
            windows.append((char_start, prompt[char_start:char_end]))
            if token_end == len(tokens):
                break
        return windows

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

    def _entities_to_units(
        self,
        entities: list[dict[str, Any]],
        *,
        prompt: str,
        task: Task,
    ) -> list[InformationUnit]:
        normalized: list[tuple[int, int, str, str, float, str, int | None]] = []
        template_spans = [match.span() for match in re.finditer(r"<[^>\n]{1,64}>", prompt)]
        for entity in entities:
            text = str(entity.get("text", "")).strip()
            provider_label = str(entity.get("label", "")).strip()
            if not text or not provider_label:
                continue
            start = int(entity.get("start", -1))
            end = int(entity.get("end", start + len(text) if start >= 0 else -1))
            if any(start < template_end and end > template_start for template_start, template_end in template_spans):
                continue
            if self._is_low_quality_entity(text, provider_label):
                continue
            mapped_label = GLINER_CATEGORY_MAP.get(
                normalize_category_token(provider_label), provider_label,
            )
            label = normalize_semantic_category(mapped_label, text=text)
            label = self._postprocess_category(
                label,
                text=text,
                start=start,
                end=end,
                prompt=prompt,
                task=task,
            )
            if label is None:
                continue
            normalized.append(
                (
                    start,
                    end,
                    label,
                    text,
                    float(entity.get("score", 1.0)),
                    provider_label,
                    int(entity["window_index"]) if entity.get("window_index") is not None else None,
                )
            )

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
                metadata={
                    "source": "gliner",
                    "gliner_score": score,
                    "gliner_provider_label": provider_label,
                    "gliner_window_index": window_index,
                    "gliner_window_count": self.last_prediction_metadata.get("window_count", 1),
                    "gliner_windowed": self.last_prediction_metadata.get("windowed", False),
                },
            )
            for index, (start, end, label, text, score, provider_label, window_index) in enumerate(deduped)
        ]

    def _dedupe(
        self,
        entities: list[tuple[int, int, str, str, float, str, int | None]],
    ) -> list[tuple[int, int, str, str, float, str, int | None]]:
        result: list[tuple[int, int, str, str, float, str, int | None]] = []
        seen_spans: set[tuple[int, int, str]] = set()
        occupied: list[tuple[int, int]] = []
        for entity in sorted(entities, key=lambda item: (item[0], -(item[1] - item[0]), -item[4])):
            start, end, label, text = entity[:4]
            key = (start, end, label)
            if key in seen_spans:
                continue
            if start >= 0 and end >= 0 and any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            result.append(entity)
            seen_spans.add(key)
            if start >= 0 and end >= 0:
                occupied.append((start, end))
        return result

    def _postprocess_category(
        self,
        label: str,
        *,
        text: str,
        start: int,
        end: int,
        prompt: str,
        task: Task,
    ) -> str | None:
        lowered = text.strip().lower()
        if label == "person_name":
            rejected_people = {
                "me", "sales manager", "general manager", "gm", "xx",
            }
            if lowered in rejected_people:
                return None
            if len(text.strip()) <= 2 and text.strip().isupper():
                return None
        if task.domain == "medical" or str(task.task_type).startswith("medical"):
            if label == "symptom" and (
                lowered in {
                    "vital signs", "pulse", "blood pressure", "respiratory rate",
                    "heart rate", "temperature", "oxygen saturation",
                }
                or re.match(
                    r"^(?:pulse|blood pressure|respiratory rate|heart rate|temperature|oxygen saturation)\b",
                    lowered,
                )
            ):
                return "vital_sign"
            if label == "medication" and lowered in {
                "medication", "medications", "current medication", "current medications",
            }:
                return None
            if label == "lab_result" and lowered in {
                "laboratory studies", "laboratory tests", "physical examination",
            }:
                return None
            if label == "age" and re.fullmatch(r"\d{1,3}", lowered):
                context = prompt[max(0, start - 16):min(len(prompt), end + 16)].lower()
                if not re.search(r"(?:aged?|year[- ]old|years? of age)", context):
                    return None
        return label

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
