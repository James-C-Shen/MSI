from __future__ import annotations

from dataclasses import dataclass
import re

from te_msi.categories import normalize_semantic_category
from te_msi.parser.overlap_resolution import STRUCTURAL_PARENT_CATEGORIES, annotate_nested_hierarchy
from te_msi.schemas import InformationUnit


@dataclass
class InformationUnitMergerValidator:
    """Align, deduplicate, and validate IU candidates from all parser stages."""

    broad_categories = {
        "prompt_content",
        "content",
        "background",
        "prompt_context",
        "legal_rule",
        "legal_reasoning",
        "fact_pattern",
        "party_argument",
        "court_conclusion",
        "task_goal",
        "constraint",
        "preference",
    }

    def merge(
        self,
        prompt: str,
        regex_units: list[InformationUnit],
        gliner_units: list[InformationUnit],
        semantic_units: list[InformationUnit],
    ) -> list[InformationUnit]:
        candidates = self._merge_candidates([regex_units, gliner_units])
        if not semantic_units:
            return self._finalize(candidates, prompt)

        merged: list[InformationUnit] = []
        semantic_by_text = {unit.raw_content.lower(): unit for unit in semantic_units if unit.raw_content}
        for candidate in candidates:
            semantic_unit = semantic_by_text.get(candidate.raw_content.lower())
            merged.append(self._choose_unit(candidate, semantic_unit, prompt))

        for unit in semantic_units:
            if not self._is_valid_semantic_unit(unit, prompt):
                continue
            if self._is_unit_covered(unit, merged):
                continue
            merged.append(unit)

        return self._finalize(merged, prompt)

    def _merge_candidates(self, groups: list[list[InformationUnit]]) -> list[InformationUnit]:
        merged: list[InformationUnit] = []
        for group in groups:
            for unit in group:
                if not self._is_valid_candidate(unit):
                    continue
                if self._is_unit_covered(unit, merged):
                    continue
                merged.append(unit)
        return sorted(merged, key=self._sort_key)

    def _choose_unit(self, candidate: InformationUnit, semantic_unit: InformationUnit | None, prompt: str) -> InformationUnit:
        if semantic_unit is None or not self._is_valid_semantic_unit(semantic_unit, prompt):
            return candidate
        semantic_unit.start = candidate.start if semantic_unit.start is None else semantic_unit.start
        semantic_unit.end = candidate.end if semantic_unit.end is None else semantic_unit.end
        return semantic_unit

    def _finalize(self, units: list[InformationUnit], prompt: str) -> list[InformationUnit]:
        units = self._resolve_same_span_conflicts(units)
        finalized: list[InformationUnit] = []
        for unit in sorted(units, key=self._sort_key):
            if not self._is_valid_candidate(unit):
                continue
            if unit.start is None or unit.end is None:
                self._attach_span(unit, prompt)
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
            if not unit.role:
                unit.role = self._infer_role(unit)
            if self._is_unit_covered(unit, finalized):
                continue
            finalized.append(unit)

        finalized.extend(self._residual_atoms(finalized, prompt))
        finalized = sorted(finalized, key=self._sort_key)
        for index, unit in enumerate(finalized, start=1):
            unit.uid = f"I{index}"
        annotate_nested_hierarchy(finalized)
        return finalized

    def _residual_atoms(
        self,
        units: list[InformationUnit],
        prompt: str,
    ) -> list[InformationUnit]:
        """Preserve uncovered text when a structural container yields to children."""

        residuals: list[InformationUnit] = []
        for parent in units:
            if parent.start is None or parent.end is None:
                continue
            category = normalize_semantic_category(parent.semantic_category, text=parent.raw_content)
            if category not in STRUCTURAL_PARENT_CATEGORIES and not (
                category == "statutory_provision" and len(parent.raw_content) > 96
            ):
                continue
            child_spans = sorted(
                (child.start, child.end)
                for child in units
                if child is not parent
                and child.start is not None
                and child.end is not None
                and parent.start <= child.start
                and parent.end >= child.end
                and (parent.start, parent.end) != (child.start, child.end)
            )
            if not child_spans:
                continue
            merged: list[list[int]] = []
            for start, end in child_spans:
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            cursor = parent.start
            gaps: list[tuple[int, int]] = []
            for start, end in merged:
                if cursor < start:
                    gaps.append((cursor, start))
                cursor = max(cursor, end)
            if cursor < parent.end:
                gaps.append((cursor, parent.end))
            for start, end in gaps:
                while start < end and (prompt[start].isspace() or prompt[start] in ",;:()[]{}"):
                    start += 1
                while end > start and (prompt[end - 1].isspace() or prompt[end - 1] in ",;:()[]{}"):
                    end -= 1
                text = prompt[start:end]
                if not self._is_meaningful_residual(text):
                    continue
                residuals.append(
                    InformationUnit(
                        uid="",
                        text=text,
                        category=parent.semantic_category,
                        role=parent.role,
                        start=start,
                        end=end,
                        metadata={
                            "source": "residual_atom",
                            "residual_parent_category": category,
                            "residual_parent_span": [parent.start, parent.end],
                        },
                    )
                )
        return residuals

    @staticmethod
    def _is_meaningful_residual(text: str) -> bool:
        words = [word.lower() for word in re.findall(r"[A-Za-z0-9]+", text)]
        if not words:
            return False
        semantic_guards = {
            "not", "no", "never", "without", "unless", "except", "before", "after",
            "under", "over", "only", "must", "shall", "cannot", "because",
        }
        if set(words) & semantic_guards or any(char.isdigit() for char in text):
            return True
        weak = {
            "a", "an", "and", "as", "at", "be", "been", "being", "but", "by", "for",
            "from", "he", "her", "him", "his", "i", "in", "is", "it", "its", "me",
            "my", "of", "on", "or", "our", "she", "that", "the", "their", "them",
            "there", "these", "they", "this", "those", "to", "was", "we", "were",
            "who", "with", "you", "your", "however", "while", "also", "see",
        }
        if all(word in weak for word in words):
            return False
        return len(text.strip()) >= 4

    def _resolve_same_span_conflicts(
        self,
        units: list[InformationUnit],
    ) -> list[InformationUnit]:
        grouped: dict[tuple[int, int], list[InformationUnit]] = {}
        unspanned: list[InformationUnit] = []
        for unit in units:
            if unit.start is None or unit.end is None:
                unspanned.append(unit)
            else:
                grouped.setdefault((unit.start, unit.end), []).append(unit)
        resolved = list(unspanned)
        for candidates in grouped.values():
            canonical = {
                normalize_semantic_category(unit.semantic_category, text=unit.raw_content)
                for unit in candidates
            }
            if len(canonical) <= 1:
                resolved.append(candidates[0])
                continue
            winner = max(candidates, key=self._same_span_priority)
            discarded = [unit for unit in candidates if unit is not winner]
            resolution = winner.metadata.setdefault("same_span_resolution", [])
            for unit in discarded:
                record = {
                    "discarded_category": unit.semantic_category,
                    "discarded_source": unit.metadata.get("source"),
                }
                if record not in resolution:
                    resolution.append(record)
            resolved.append(winner)
        return resolved

    def _same_span_priority(self, unit: InformationUnit) -> tuple[int, int, float, str]:
        category = normalize_semantic_category(unit.semantic_category, text=unit.raw_content)
        source = unit.metadata.get("source")
        source_values = {str(value) for value in source} if isinstance(source, list) else {str(source)}
        deterministic = not bool(source_values & {"gliner", "llm", "semantic_llm"})
        category_priority = {
            "holding_slot": 100,
            "route_destination": 90,
            "route_origin": 90,
            "travel_date": 88,
            "hospital": 86 if self._looks_like_medical_institution(unit.raw_content) else 65,
            "medical_history": 84,
            "diagnosis": 82,
            "city": 80,
            "destination": 78,
            "organization": 76,
            "location": 70,
            "date": 68,
        }.get(category, 60)
        precise = int(not self._is_broad(unit))
        confidence = float(unit.metadata.get("gliner_score", 1.0 if deterministic else 0.0))
        return (precise, category_priority + int(deterministic), confidence, category)

    @staticmethod
    def _looks_like_medical_institution(text: str) -> bool:
        lowered = str(text).lower()
        return any(
            marker in lowered
            for marker in (
                "hospital", "clinic", "medical center", "medical centre",
                "health center", "health centre", "healthcare", "infirmary",
            )
        )

    def _attach_span(self, unit: InformationUnit, prompt: str) -> None:
        start = prompt.lower().find(unit.raw_content.lower())
        if start >= 0:
            unit.start = start
            unit.end = start + len(unit.raw_content)

    def _is_valid_candidate(self, unit: InformationUnit) -> bool:
        return bool(unit.raw_content and unit.semantic_category)

    def _infer_role(self, unit: InformationUnit) -> str:
        medical_roles = {
            "age": "reasoning_evidence",
            "gender": "reasoning_evidence",
            "symptom": "reasoning_evidence",
            "disease": "reasoning_evidence",
            "medical_history": "reasoning_evidence",
            "exposure_history": "reasoning_evidence",
            "lab_test": "reasoning_evidence",
            "hospital": "context",
            "time": "context",
            "task_goal": "task_goal",
        }
        return medical_roles.get(unit.semantic_category, "reasoning_evidence")

    def _is_valid_semantic_unit(self, unit: InformationUnit, prompt: str) -> bool:
        if not self._is_valid_candidate(unit):
            return False
        if unit.raw_content.lower() in prompt.lower():
            return True
        return unit.semantic_category.lower().replace(" ", "_") in {
            "task_goal",
            "constraint",
            "preference",
            "reasoning_evidence",
        }

    def _is_unit_covered(self, unit: InformationUnit, merged: list[InformationUnit]) -> bool:
        text = unit.raw_content.lower()
        for existing in merged:
            existing_text = existing.raw_content.lower()
            same_category = unit.semantic_category == existing.semantic_category
            same_canonical_category = self._same_canonical_category(unit, existing)
            if text == existing_text and same_canonical_category:
                has_spans = all(value is not None for value in (unit.start, unit.end, existing.start, existing.end))
                if not has_spans or (
                    unit.start == existing.start and unit.end == existing.end
                ):
                    return True
                continue
            has_spans = all(value is not None for value in (unit.start, unit.end, existing.start, existing.end))
            if same_category and (text in existing_text or existing_text in text) and (
                not has_spans or self._overlaps(unit, existing)
            ):
                return True
            if self._overlaps(unit, existing):
                if self._is_broad(unit) != self._is_broad(existing):
                    continue
                if same_category:
                    return True
        return False

    @staticmethod
    def _same_canonical_category(left: InformationUnit, right: InformationUnit) -> bool:
        left_category = normalize_semantic_category(
            left.semantic_category,
            text=left.raw_content,
        )
        right_category = normalize_semantic_category(
            right.semantic_category,
            text=right.raw_content,
        )
        if "unknown" in {left_category, right_category}:
            return left.semantic_category == right.semantic_category
        return left_category == right_category

    def _is_broad(self, unit: InformationUnit) -> bool:
        return str(unit.semantic_category).lower() in self.broad_categories

    def _overlaps(self, left: InformationUnit, right: InformationUnit) -> bool:
        if left.start is None or left.end is None or right.start is None or right.end is None:
            return False
        return not (left.end <= right.start or left.start >= right.end)

    def _sort_key(self, unit: InformationUnit) -> tuple[int, str]:
        return (unit.start if unit.start is not None else 10**9, unit.raw_content)
