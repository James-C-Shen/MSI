from __future__ import annotations

import re

from te_msi.schemas import Task


class RuleBasedTaskParser:
    """Infer the task type and instruction from a raw prompt."""

    def parse(
        self,
        prompt: str,
        task_id: str = "iu_parse_demo",
        task_type: str | None = None,
        instruction: str | None = None,
        threshold: float = 0.8,
    ) -> Task:
        inferred_instruction = instruction or self._infer_instruction(prompt)
        inferred_task_type = task_type or self._infer_task_type(prompt, inferred_instruction)
        return Task(
            task_id=task_id,
            task_type=inferred_task_type,
            instruction=inferred_instruction,
            utility_threshold=threshold,
        )

    def _infer_task_type(self, prompt: str, instruction: str) -> str:
        text = f"{prompt} {instruction}".lower()
        if any(token in text for token in ("治疗建议", "诊断", "确诊", "hiv", "cd4", "medical", "treatment")):
            return "medical_recommendation"
        if any(token in text for token in ("投资", "理财", "收入", "负债", "financial", "finance")):
            return "financial_advice"
        if any(token in text for token in ("润色", "总结", "改写", "summarize", "polish", "rewrite")):
            return "document_polishing"
        return "general_qa"

    def _infer_instruction(self, prompt: str) -> str:
        patterns = [
            r"(?:请)?(生成[^，。\n\r,;；]*建议)",
            r"(?:请)?(总结[^，。\n\r,;；]*)",
            r"(?:请)?(润色[^，。\n\r,;；]*)",
            r"(?:please\s+)?(generate[^,.:\n\r]*advice)",
            r"(?:please\s+)?(summarize[^,.:\n\r]*)",
            r"(?:please\s+)?(polish[^,.:\n\r]*)",
        ]
        for pattern in patterns:
            match = re.search(pattern, prompt, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return "answer the user request"

