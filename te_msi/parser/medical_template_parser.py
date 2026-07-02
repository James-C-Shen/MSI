from __future__ import annotations

import re
from dataclasses import dataclass

from te_msi.schemas import InformationUnit, Task


@dataclass
class MedicalTemplateParser:
    """Fast parser for templated English medical diagnosis prompts."""

    pattern: re.Pattern = re.compile(
        r"A\s+(?P<age>\d+-year-old)\s+(?P<gender>male|female)\s+presents\s+"
        r"(?:with\s+)?the symptoms of\s+(?P<symptoms>.*?)\.\s*"
        r"(?P<question>What is the likely diagnosis\?)",
        re.IGNORECASE,
    )

    def parse(self, prompt: str, seed_task: Task) -> tuple[Task, list[InformationUnit]] | None:
        match = self.pattern.search(prompt)
        if not match:
            return None

        task = Task(
            task_id=seed_task.task_id,
            task_type="medical_diagnosis",
            instruction=match.group("question"),
            domain="medical",
            utility_threshold=seed_task.utility_threshold,
            metadata={**seed_task.metadata, "parser": "medical_template"},
        )
        units = [
            self._unit("I1", match.group("age"), "age", "reasoning_evidence", match.start("age"), match.end("age")),
            self._unit("I2", match.group("gender"), "gender", "reasoning_evidence", match.start("gender"), match.end("gender")),
        ]

        symptom_start = match.start("symptoms")
        for symptom in self._split_symptoms(match.group("symptoms")):
            start = prompt.find(symptom, symptom_start)
            if start < 0:
                continue
            units.append(
                self._unit(
                    f"I{len(units) + 1}",
                    symptom,
                    "symptom",
                    "reasoning_evidence",
                    start,
                    start + len(symptom),
                )
            )

        units.append(
            self._unit(
                f"I{len(units) + 1}",
                match.group("question"),
                "task_goal",
                "task_goal",
                match.start("question"),
                match.end("question"),
            )
        )
        return task, units

    def _split_symptoms(self, symptoms: str) -> list[str]:
        return [part.strip(" .;:") for part in symptoms.split(",") if part.strip(" .;:")]

    def _unit(self, uid: str, text: str, category: str, role: str, start: int, end: int) -> InformationUnit:
        return InformationUnit(
            uid=uid,
            text=text,
            category=category,
            role=role,
            sensitivity=0.0,
            task_dependency=0.0,
            start=start,
            end=end,
            metadata={"source": ["medical_template"]},
        )
