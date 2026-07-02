from __future__ import annotations

import re
from dataclasses import dataclass

from te_msi.schemas import InformationUnit, Task


@dataclass
class LegalCaseHOLDTemplateParser:
    """Fast parser for CaseHOLD-style legal holding selection prompts."""

    holding_pattern: re.Pattern = re.compile(r"<HOLDING>")
    statute_pattern: re.Pattern = re.compile(r"\d+\s+U\.S\.C\.\s+§+\s*[\w().\-]+")
    case_pattern: re.Pattern = re.compile(
        r"\b[A-Z][A-Za-z.&'\- ]+\s+v\.\s+[A-Z][A-Za-z.&'\- ]+,\s+"
        r"\d+\s+[A-Z][A-Za-z.\d]*\s*\d+(?:\s*\([^)]+\))?",
    )

    legal_rule_keywords = (
        "qualify as",
        "for purposes of",
        "defining",
        "violent felony",
        "violent crime",
        "violent crimes",
        "crime of violence",
        "offense",
        "offenses",
        "sentence",
        "sentences",
        "enhancing",
        "career offenders",
    )
    legal_reasoning_keywords = (
        "because",
        "based on",
        "therefore",
        "substantial risk",
        "inherently dangerous",
        "no peaceful purpose",
        "by its very nature",
        "risk that",
    )
    fact_pattern_keywords = (
        "making the bomb",
        "possession of",
        "firebombs",
        "cohorts",
        "victim",
        "property of another",
        "person or property",
    )

    def parse(self, prompt: str, seed_task: Task) -> tuple[Task, list[InformationUnit]] | None:
        if "<HOLDING>" not in prompt:
            return None

        task = Task(
            task_id=seed_task.task_id,
            task_type="legal_holding_selection",
            instruction="Select or infer the legal holding that fills <HOLDING>.",
            domain="legal",
            utility_threshold=seed_task.utility_threshold,
            metadata={**seed_task.metadata, "dataset": "casehold", "parser": "legal_casehold_template"},
        )

        units: list[InformationUnit] = []
        for match in self.holding_pattern.finditer(prompt):
            units.append(
                self._unit(match.group(0), "holding_slot", "target_slot", match.start(), match.end(), ["casehold_marker"])
            )
        for match in self.statute_pattern.finditer(prompt):
            units.append(
                self._unit(match.group(0), "statute_citation", "legal_authority", match.start(), match.end(), ["legal_regex"])
            )
        for match in self.case_pattern.finditer(prompt):
            text = match.group(0).rstrip(" ,;")
            start = match.start()
            if text.startswith("See "):
                text = text[4:]
                start += 4
            units.append(
                self._unit(text, "case_citation", "precedent", start, start + len(text), ["legal_regex"])
            )

        for sentence, start, end in self._split_sentences(prompt):
            sentence_units = self._sentence_units(sentence, start, end)
            units.extend(sentence_units)

        return task, self._finalize(units)

    def _sentence_units(self, sentence: str, start: int, end: int) -> list[InformationUnit]:
        lower = sentence.lower()
        matched_sources: list[str] = []
        if any(keyword in lower for keyword in self.legal_rule_keywords):
            matched_sources.append("legal_sentence_rule")
            category = "legal_rule"
            role = "reasoning_evidence"
        elif any(keyword in lower for keyword in self.legal_reasoning_keywords):
            matched_sources.append("legal_sentence_rule")
            category = "legal_reasoning"
            role = "reasoning_evidence"
        elif any(keyword in lower for keyword in self.fact_pattern_keywords):
            matched_sources.append("legal_sentence_rule")
            category = "fact_pattern"
            role = "factual_context"
        else:
            return []

        if category == "legal_rule" and any(keyword in lower for keyword in self.legal_reasoning_keywords):
            matched_sources.append("legal_reasoning_rule")

        return [self._unit(sentence, category, role, start, end, matched_sources)]

    def _split_sentences(self, prompt: str) -> list[tuple[str, int, int]]:
        protected = prompt
        placeholders = {
            "U.S.C.": "U<prd>S<prd>C<prd>",
            "F.3d": "F<prd>3d",
            "F.Supp.": "F<prd>Supp<prd>",
            "Cir.": "Cir<prd>",
            "v.": "v<prd>",
        }
        for text, placeholder in placeholders.items():
            protected = protected.replace(text, placeholder)

        sentences: list[tuple[str, int, int]] = []
        cursor = 0
        for match in re.finditer(r"\.\s+", protected):
            end = match.end() - 1
            sentence = protected[cursor:end].replace("<prd>", ".").strip()
            if sentence:
                start = self._find_sentence_start(prompt, sentence, cursor)
                sentences.append((sentence, start, start + len(sentence)))
            cursor = match.end()

        sentence = protected[cursor:].replace("<prd>", ".").strip(" ,;")
        if sentence:
            start = self._find_sentence_start(prompt, sentence, cursor)
            sentences.append((sentence, start, start + len(sentence)))
        return sentences

    def _find_sentence_start(self, prompt: str, sentence: str, fallback: int) -> int:
        start = prompt.find(sentence, max(0, fallback - 5))
        if start >= 0:
            return start
        start = prompt.find(sentence)
        return start if start >= 0 else fallback

    def _finalize(self, units: list[InformationUnit]) -> list[InformationUnit]:
        result: list[InformationUnit] = []
        seen_text: set[str] = set()
        for unit in sorted(units, key=lambda item: self._sort_key(item)):
            key = unit.raw_content
            if key in seen_text:
                continue
            if self._is_overlapped_by_specific_unit(unit, result):
                continue
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
            result.append(unit)
            seen_text.add(key)

        for index, unit in enumerate(result, start=1):
            unit.uid = f"I{index}"
        return result

    def _is_overlapped_by_specific_unit(self, unit: InformationUnit, result: list[InformationUnit]) -> bool:
        if unit.semantic_category in {"holding_slot", "statute_citation", "case_citation"}:
            return False
        for existing in result:
            if existing.semantic_category not in {"holding_slot", "statute_citation", "case_citation"}:
                continue
            if not (unit.end <= existing.start or unit.start >= existing.end):
                return True
        return False

    def _sort_key(self, unit: InformationUnit) -> tuple[int, int]:
        priority = {"holding_slot": 0, "statute_citation": 1, "case_citation": 2}
        return (unit.start if unit.start is not None else 10**9, priority.get(unit.semantic_category, 99))

    def _unit(
        self,
        text: str,
        category: str,
        role: str,
        start: int,
        end: int,
        source: list[str],
    ) -> InformationUnit:
        return InformationUnit(
            uid="",
            text=text,
            category=category,
            role=role,
            sensitivity=0.0,
            task_dependency=0.0,
            start=start,
            end=end,
            metadata={"source": source},
        )
