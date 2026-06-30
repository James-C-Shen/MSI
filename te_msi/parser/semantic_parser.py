from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from te_msi.parser.few_shot_examples import render_few_shot_examples
from te_msi.schemas import InformationUnit, Task


class SemanticLLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


@dataclass
class LlamaSemanticParser:
    """LLM-based semantic parser for task goals, constraints, and reasoning roles."""

    llm_client: SemanticLLMClient | None
    use_few_shot: bool = True

    def preload(self) -> None:
        if self.llm_client is not None and hasattr(self.llm_client, "preload"):
            self.llm_client.preload()

    def parse(
        self,
        prompt: str,
        task: Task,
        candidates: list[InformationUnit],
    ) -> tuple[Task, list[InformationUnit]]:
        if self.llm_client is None:
            return task, []
        raw = self.llm_client.generate(self.build_prompt(prompt, task, candidates))
        return self.parse_json(raw, task)

    def build_prompt(self, prompt: str, task: Task, candidates: list[InformationUnit]) -> str:
        candidate_payload = [
            {
                "uid": unit.uid,
                "text": unit.text,
                "category": unit.category,
                "source": unit.metadata.get("source"),
                "start": unit.start,
                "end": unit.end,
                "privacy_risk": unit.privacy_risk,
                "task_dependency": unit.task_dependency,
            }
            for unit in candidates
        ]
        few_shot_block = f"\n\n{render_few_shot_examples()}" if self.use_few_shot else ""
        return (
            "Identify the task category and parse the prompt into Information Units.\n"
            "Use Regex and GLiNER candidates as span evidence. Do not discard explicit candidate spans.\n"
            "Llama should focus on semantic roles: task_goal, constraint, preference, reasoning_evidence, "
            "patient_profile, financial_condition, legal_fact, travel_requirement, and document_content.\n"
            "The task_type should be a concise snake_case category inferred from the prompt, "
            "such as medical_recommendation, medical_diagnosis, financial_advice, legal_consultation, "
            "travel_planning, study_planning, document_polishing, or general_qa. You may create a better "
            "snake_case category when these do not fit.\n"
            "Return strict JSON with this schema:\n"
            "{\n"
            '  "task": {"task_type": "...", "instruction": "..."},\n'
            '  "information_units": [\n'
            '    {"id": "I1", "raw_content": "...", "semantic_category": "...", '
            '"privacy_risk": 0.0, "task_dependency": 0.0}\n'
            "  ]\n"
            "}\n"
            "For this extraction stage, privacy_risk and task_dependency must be 0.0.\n"
            "Always include the user's task goal/instruction as one Information Unit. "
            "Add Constraint, Preference, or ReasoningEvidence units when they are expressed in the prompt.\n"
            "Prefer raw_content spans copied from the prompt; avoid hallucinated facts.\n"
            f"{few_shot_block}\n\n"
            f"Seed task type: {task.task_type}\n"
            f"Seed instruction: {task.instruction}\n"
            f"Prompt: {prompt}\n"
            f"Regex/GLiNER candidates: {json.dumps(candidate_payload, ensure_ascii=False)}"
        )

    def parse_json(self, raw: str, seed_task: Task) -> tuple[Task, list[InformationUnit]]:
        payload = json.loads(self._extract_json_payload(raw))
        if isinstance(payload, list):
            return seed_task, self._parse_units(payload)

        task_payload = payload.get("task", {})
        parsed_task = Task(
            task_id=seed_task.task_id,
            task_type=task_payload.get("task_type") or seed_task.task_type,
            instruction=self._choose_instruction(task_payload.get("instruction"), seed_task.instruction),
            domain=seed_task.domain,
            utility_threshold=seed_task.utility_threshold,
            metadata=dict(seed_task.metadata),
        )
        units_payload = payload.get("information_units", [])
        return parsed_task, self._parse_units(units_payload)

    def _parse_units(self, payload: list[dict]) -> list[InformationUnit]:
        units: list[InformationUnit] = []
        for index, item in enumerate(payload):
            unit = InformationUnit(
                uid=item.get("id", item.get("uid", f"I{index + 1}")),
                text=item.get("raw_content", item.get("x_i")),
                category=item.get("semantic_category", item.get("c_i")),
                sensitivity=0.0,
                task_dependency=0.0,
                metadata={"source": "llama_semantic"},
            )
            units.append(unit)
        return units

    def _choose_instruction(self, llm_instruction: str | None, seed_instruction: str) -> str:
        if llm_instruction and not self._is_placeholder_instruction(llm_instruction):
            return llm_instruction
        return seed_instruction

    def _is_placeholder_instruction(self, instruction: str | None) -> bool:
        if not instruction:
            return True
        normalized = instruction.strip().lower()
        return normalized in {"answer the user request", "answer user request", "回答用户请求"}

    def _extract_json_payload(self, raw: str) -> str:
        stripped = raw.strip()
        if (stripped.startswith("[") and stripped.endswith("]")) or (
            stripped.startswith("{") and stripped.endswith("}")
        ):
            return stripped
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", stripped)
        if not match:
            raise ValueError("LLM output does not contain a JSON payload")
        return match.group(0)
