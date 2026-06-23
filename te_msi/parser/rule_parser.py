from __future__ import annotations

import re

from te_msi.schemas import InformationUnit, Task


class RuleInformationParser:
    """Local-first rule parser for the Milestone 1 runnable system."""

    patterns = [
        ("lab_test", re.compile(r"\b(?:CD4|HbA1c|ALT|AST|CRP)\s*=\s*[0-9.]+", re.IGNORECASE)),
        ("disease", re.compile(r"\b(?:HIV|diabetes|hypertension|pneumonia|hepatitis)\b", re.IGNORECASE)),
        ("hospital", re.compile(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\s+Hospital\b")),
        ("time", re.compile(r"\b(?:yesterday|today|recently|last\s+week)\b", re.IGNORECASE)),
        ("name", re.compile(r"\bZhang\s+San\b|\bLi\s+Si\b|\bAlice\b|\bBob\b", re.IGNORECASE)),
    ]

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        matches: list[tuple[int, int, str, str]] = []
        for category, pattern in self.patterns:
            for match in pattern.finditer(prompt):
                matches.append((match.start(), match.end(), category, match.group(0)))

        task_goal = self._task_goal(prompt, task)
        if task_goal:
            start = prompt.lower().find(task_goal.lower())
            if start >= 0:
                matches.append((start, start + len(task_goal), "task_goal", task_goal))

        matches = self._dedupe(matches)
        if not matches:
            matches = [(0, len(prompt), "prompt_content", prompt)]

        return [
            InformationUnit(
                uid=f"u{index + 1}",
                text=text,
                category=category,
                start=start,
                end=end,
            )
            for index, (start, end, category, text) in enumerate(sorted(matches))
        ]

    def _task_goal(self, prompt: str, task: Task) -> str | None:
        lower = prompt.lower()
        for phrase in ("generate treatment advice", "treatment advice", "summarize", "polish"):
            if phrase in lower:
                return prompt[lower.index(phrase) : lower.index(phrase) + len(phrase)]
        return task.instruction if task.instruction and task.instruction.lower() in lower else None

    def _dedupe(self, matches: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        result: list[tuple[int, int, str, str]] = []
        occupied: list[tuple[int, int]] = []
        priority = {"lab_test": 0, "disease": 1, "hospital": 2, "name": 3, "time": 4, "task_goal": 5}
        for start, end, category, text in sorted(matches, key=lambda item: (priority.get(item[2], 99), item[0])):
            if any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            result.append((start, end, category, text))
            occupied.append((start, end))
        return result

