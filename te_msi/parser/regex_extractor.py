from __future__ import annotations

import re
from dataclasses import dataclass, field

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import InformationUnit, Task


@dataclass
class RegexInformationExtractor:
    """Deterministic span extractor for high-precision IU candidates."""

    rule_parser: RuleInformationParser = field(default_factory=RuleInformationParser)

    def preload(self) -> None:
        return None

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        units = self.rule_parser.parse(prompt, task)
        for unit in units:
            if unit.start is not None and unit.end is not None and prompt[unit.start:unit.end] != unit.raw_content:
                unit.raw_content = prompt[unit.start:unit.end]
        generic_units = self._generic_units(prompt)
        if generic_units:
            units = [unit for unit in units if unit.semantic_category != "prompt_content"]
            units = generic_units + units
        for unit in units:
            unit.metadata.setdefault("source", "regex")
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
        return units

    def _generic_units(self, prompt: str) -> list[InformationUnit]:
        matches: list[tuple[int, int, str, str]] = []
        patterns = [
            ("email", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)),
            ("url", re.compile(r"\bhttps?://[^\s<>\"]+", re.IGNORECASE)),
            (
                "phone",
                re.compile(
                    r"\b(?:phone|mobile|telephone|call|contact|reach(?:\s+me)?)"
                    r"(?:\s+(?:number|is|me|at))?\s*[:=-]?\s*"
                    r"(\+?\d[\d() .-]{7,}\d)",
                    re.IGNORECASE,
                ),
            ),
            ("phone", re.compile(r"(?<!\w)(\+\d[\d() .-]{7,}\d)(?!\w)")),
            ("phone", re.compile(r"(?<!\d)(\(?\d{3}\)?[- .]\d{3}[- .]\d{4})(?!\d)")),
            ("date", re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b")),
            (
                "person_name",
                re.compile(
                    r"(?i:\b(?:my name is|my name's|I am|I'm|this is)\s+)"
                    r"((?!looking\b|planning\b|trying\b|going\b|writing\b|asking\b)"
                    r"[A-Z][a-z'’-]+(?:\s+[A-Z][a-z'’-]+){1,3})",
                ),
            ),
            (
                "organization",
                re.compile(
                    r"\b(?:[A-Z][\w'’.-]*\s+){0,5}[A-Z][\w'’.-]*\s+"
                    r"(?:Inc\.?|Corp\.?|Corporation|Company|Co\.?|LLC|Ltd\.?|University|College|"
                    r"Hospital|Clinic|Bank|Court|Courts|Department|Agency|Association|Institute|System|Sys\.?)\b"
                ),
            ),
            (
                "location",
                re.compile(
                    r"\b(?:in|from|to|at|near|within)\s+"
                    r"([A-Z][\w'’.-]+(?:\s+[A-Z][\w'’.-]+){0,3})"
                    r"(?=\s*(?:[,.;!?)]|\b(?:for|on|with|where|who|which|that|and)\b|$))"
                ),
            ),
        ]
        for category, pattern in patterns:
            for match in pattern.finditer(prompt):
                group = 1 if match.lastindex else 0
                start, end = match.start(group), match.end(group)
                matches.append((start, end, category, prompt[start:end]))

        task_goal = self._task_goal(prompt)
        if task_goal is not None:
            matches.append((*task_goal, "task_goal", prompt[task_goal[0]:task_goal[1]]))
        matches.extend(self._clause_units(prompt))

        seen: set[tuple[int, int, str]] = set()
        units: list[InformationUnit] = []
        for start, end, category, text in sorted(matches, key=lambda item: (item[0], item[1], item[2])):
            key = (start, end, category)
            if key in seen or not text.strip():
                continue
            seen.add(key)
            units.append(
                InformationUnit(
                    uid=f"G{len(units) + 1}",
                    text=text,
                    category=category,
                    role="task_goal" if category == "task_goal" else None,
                    start=start,
                    end=end,
                    metadata={"source": "generic_regex"},
                )
            )
        return units

    @staticmethod
    def _task_goal(prompt: str) -> tuple[int, int] | None:
        leading = re.match(
            r"\s*(?:please\s+)?(?:summarize|rewrite|polish|translate|explain|analy[sz]e|compare|"
            r"classify|extract|generate|create|write|list|identify|select|infer|recommend|answer)\b",
            prompt,
            re.IGNORECASE,
        )
        if leading:
            start = leading.start()
            while start < leading.end() and prompt[start].isspace():
                start += 1
            return start, leading.end()
        questions: list[tuple[int, int]] = []
        for question_mark in re.finditer(r"\?", prompt):
            end = question_mark.end()
            boundaries = list(
                re.finditer(
                    r"(?:\A|(?<=[.!?])\s+|\n+)",
                    prompt[: question_mark.start()],
                )
            )
            start = boundaries[-1].end() if boundaries else 0
            while start < end and prompt[start].isspace():
                start += 1
            if 2 <= end - start <= 500:
                questions.append((start, end))
        if questions:
            for start, end in reversed(questions):
                question = prompt[start:end]
                if re.search(r"\b(?:which|what|who|when|where|why|how)\b", question, re.IGNORECASE):
                    return start, end
            return questions[-1]
        return None

    @staticmethod
    def _clause_units(prompt: str) -> list[tuple[int, int, str, str]]:
        results: list[tuple[int, int, str, str]] = []
        clause_pattern = re.compile(r"[^\n.!?;]{1,240}(?:[.!?;]|$)")
        for match in clause_pattern.finditer(prompt):
            text = match.group(0)
            lowered = text.lower()
            categories: list[str] = []
            if re.search(r"\b(?:prefer|preference|would like|interested in|favorite|favourite)\b", lowered):
                categories.append("preference")
            if re.search(r"\b(?:must|must not|do not|don't|without|only|avoid|at least|at most|required?)\b", lowered):
                categories.append("constraint")
            if not categories:
                continue
            left_trim = len(text) - len(text.lstrip())
            right = len(text.rstrip())
            start = match.start() + left_trim
            end = match.start() + right
            for category in categories:
                results.append((start, end, category, prompt[start:end]))
        return results
