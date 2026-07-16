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
        domain_units = self._domain_units(prompt, task)
        if generic_units or domain_units:
            units = [unit for unit in units if unit.semantic_category != "prompt_content"]
            units = generic_units + domain_units + units
        for unit in units:
            unit.metadata.setdefault("source", "regex")
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
        return units

    def _domain_units(self, prompt: str, task: Task) -> list[InformationUnit]:
        """Extract common high-precision slots before an optional NER call.

        These patterns are deliberately dataset-independent: they describe
        common medical, temporal, financial, and identity forms that happen to
        be frequent in the four evaluation corpora.
        """

        specs: list[tuple[str, re.Pattern[str], int]] = [
            (
                "age",
                re.compile(r"\b(\d{1,3}(?:\s+and\s+(?:a\s+)?half|\s*1/2)?\s+years?\s+old)\b", re.IGNORECASE),
                1,
            ),
            (
                "date",
                re.compile(
                    r"\b((?:January|February|March|April|May|June|July|August|September|"
                    r"October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?)\b",
                    re.IGNORECASE,
                ),
                1,
            ),
            (
                "date",
                re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", re.IGNORECASE),
                1,
            ),
            (
                "budget",
                re.compile(
                    r"(?<!\w)((?:US\$|USD\s*|GBP\s*|EUR\s*|[£$€])\s*"
                    r"\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:[KMB]|million|billion))?)",
                    re.IGNORECASE,
                ),
                1,
            ),
        ]
        medical = task.domain == "medical" or str(task.task_type).startswith("medical")
        legal = task.domain == "legal" or str(task.task_type).startswith("legal")
        if legal:
            month_names = (
                "January|February|March|April|May|June|July|August|September|October|November|December"
            )
            specs.extend(
                [
                    ("date", re.compile(r"\b((?:18|19|20)\d{2})\b"), 1),
                    ("date", re.compile(rf"\b((?:early|mid|late)[- ](?:{month_names}))\b", re.IGNORECASE), 1),
                    (
                        "duration",
                        re.compile(r"\b((?:one|two|three|four|five|six|seven|eight|nine|ten|several)\s+(?:days?|weeks?|months?|years?))\b", re.IGNORECASE),
                        1,
                    ),
                    ("organization", re.compile(r"\b((?:City|County|State)\s+of\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,4})\b"), 1),
                    ("organization", re.compile(r"\b((?:Regents\s+of\s+)?Univ\.\s+of\s+[A-Z][A-Za-z. ]{1,40})", re.IGNORECASE), 1),
                    ("legal_party", re.compile(r"\b([A-Z][A-Za-z'’.-]+)\s+v\.\s+[A-Z][A-Za-z'’.-]+\b"), 1),
                    ("legal_party", re.compile(r"\b[A-Z][A-Za-z'’.-]+\s+v\.\s+([A-Z][A-Za-z'’.-]+)\b"), 1),
                ]
            )
        if medical:
            symptom_terms = (
                "abdominal pain|back pain|chest pain|shortness of breath|difficulty breathing|"
                "nausea|vomiting|diarrhea|constipation|fever|chills|fatigue|weakness|dizziness|"
                "headache|cough|rhinorrhea|conjunctivitis|rash|itching|swelling|edema|"
                "tenderness|numbness|tingling|sensory loss|weight loss|weight gain|"
                "palpitations|syncope|seizure|confusion|bleeding|discharge|cramping"
            )
            specs.extend(
                [
                    (
                        "vital_sign",
                        re.compile(
                            r"\b((?:blood pressure|heart rate|pulse|respiratory rate|temperature|"
                            r"oxygen saturation|vital signs)(?:\s+(?:is|of|was|are|were|=|:)\s*"
                            r"\d+(?:\.\d+)?(?:/\d+)?\s*(?:%|°?[CF]|bpm|mmHg)?)?)\b",
                            re.IGNORECASE,
                        ),
                        1,
                    ),
                    (
                        "lab_result",
                        re.compile(
                            r"\b((?:WBC|RBC|CRP|CD4|HbA1c|ALT|AST|TSH|INR|creatinine|"
                            r"hemoglobin|platelets?|sodium|potassium|glucose|bilirubin)"
                            r"\s*(?:level\s*)?(?:is|of|was|=|:)\s*\d+(?:\.\d+)?"
                            r"(?:\s*[A-Za-z/%µμ.]+)?)\b",
                            re.IGNORECASE,
                        ),
                        1,
                    ),
                    ("symptom", re.compile(rf"\b({symptom_terms})\b", re.IGNORECASE), 1),
                    (
                        "medical_history",
                        re.compile(r"\b(?:history of|previously diagnosed with)\s+([^,.;]{2,80})", re.IGNORECASE),
                        1,
                    ),
                    (
                        "medication",
                        re.compile(r"\b(?:taking|takes|treated with|prescribed|receiving)\s+([^,.;]{2,60})", re.IGNORECASE),
                        1,
                    ),
                    (
                        "duration",
                        re.compile(r"\b((?:for|over the (?:past|last))\s+(?:\d+|several|a few)\s+(?:hours?|days?|weeks?|months?|years?))\b", re.IGNORECASE),
                        1,
                    ),
                ]
            )

        matches: list[tuple[int, int, str, str]] = []
        for category, pattern, group in specs:
            for match in pattern.finditer(prompt):
                start, end = match.start(group), match.end(group)
                text = prompt[start:end].strip(" \t\r\n,.;:")
                if not text:
                    continue
                adjusted_start = prompt.find(text, start, end)
                resolved_category = category
                if resolved_category == "budget":
                    resolved_category = self._classify_money(
                        prompt, adjusted_start, adjusted_start + len(text), task
                    )
                if resolved_category == "medication" and re.search(
                    r"\b(?:recommended\s+)?(?:first[- ]line\s+)?treatment\b",
                    text,
                    re.IGNORECASE,
                ):
                    # ``receiving recommended first-line treatment for ...``
                    # describes a treatment relation, not a drug value.  The
                    # old bounded wildcard also truncated long clauses and
                    # created crossing spans with the actual diagnosis.
                    continue
                matches.append((adjusted_start, adjusted_start + len(text), resolved_category, text))

        seen: set[tuple[int, int, str]] = set()
        units: list[InformationUnit] = []
        for start, end, category, text in sorted(matches):
            key = (start, end, category)
            if key in seen:
                continue
            seen.add(key)
            units.append(
                InformationUnit(
                    uid=f"D{len(units) + 1}",
                    text=text,
                    category=category,
                    start=start,
                    end=end,
                    metadata={"source": "domain_regex", "rule_family": "common_domain_v1"},
                )
            )
        return units

    @staticmethod
    def _classify_money(prompt: str, start: int, end: int, task: Task) -> str:
        if task.domain == "travel" or str(task.task_type) in {"travel_planning", "tourism"}:
            return "budget"
        window_start, window_end = max(0, start - 64), min(len(prompt), end + 64)
        context = prompt[window_start:window_end].lower()
        amount_center = (start + end) / 2 - window_start
        patterns = {
            "income": r"\b(?:salary|income|wages?|pay|earn(?:s|ed|ing)?|compensation)\b",
            "debt": r"\b(?:debt|loan|mortgage|owe|repay|liabilit)\w*\b",
            "budget": r"\b(?:budget|spend|afford|cost|price|maximum|max|under|within)\b",
        }
        nearest: list[tuple[float, str]] = []
        for category, pattern in patterns.items():
            for match in re.finditer(pattern, context):
                nearest.append((abs((match.start() + match.end()) / 2 - amount_center), category))
        if nearest:
            return min(nearest)[1]
        return "asset"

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
            if set(categories) == {"preference", "constraint"}:
                preference_cue = re.search(
                    r"\b(?:prefer|preference|would like|interested in|favorite|favourite)\b",
                    text,
                    re.IGNORECASE,
                )
                constraint_cue = re.search(
                    r"\b(?:must|must not|do not|don't|without|only|avoid|at least|at most|required?)\b",
                    text,
                    re.IGNORECASE,
                )
                if preference_cue and constraint_cue and preference_cue.start() < constraint_cue.start():
                    separators = list(
                        re.finditer(r"\s+(?:and|but)\s+", text[preference_cue.end():constraint_cue.start()], re.IGNORECASE)
                    )
                    if separators:
                        separator = separators[-1]
                        split_start = preference_cue.end() + separator.start()
                        split_end = preference_cue.end() + separator.end()
                        pref_start = start
                        pref_end = match.start() + split_start
                        constraint_start = match.start() + split_end
                        while pref_end > pref_start and prompt[pref_end - 1].isspace():
                            pref_end -= 1
                        while constraint_start < end and prompt[constraint_start].isspace():
                            constraint_start += 1
                        return_value = [
                            (pref_start, pref_end, "preference", prompt[pref_start:pref_end]),
                            (constraint_start, end, "constraint", prompt[constraint_start:end]),
                        ]
                        results.extend(return_value)
                        continue
            for category in categories:
                results.append((start, end, category, prompt[start:end]))
        return results
