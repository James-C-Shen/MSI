from __future__ import annotations

from dataclasses import dataclass

from te_msi.categories import normalize_semantic_category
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

        for index, unit in enumerate(finalized, start=1):
            unit.uid = f"I{index}"
        return finalized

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
