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
            domain=self._infer_domain(inferred_task_type),
            utility_threshold=threshold,
        )

    def _infer_domain(self, task_type: str) -> str | None:
        if task_type in {"medical_diagnosis", "medical_recommendation"}:
            return "medical"
        if task_type in {"financial_advice"}:
            return "finance"
        if task_type in {"legal_consultation", "legal_holding_selection"}:
            return "legal"
        if task_type in {"travel_planning"}:
            return "travel"
        if task_type in {"study_planning"}:
            return "education"
        if task_type in {"document_polishing"}:
            return "document"
        return None

    def _infer_task_type(self, prompt: str, instruction: str) -> str:
        text = f"{prompt} {instruction}".lower()
        if "<holding>" in text:
            return "legal_holding_selection"
        if any(token in text for token in ("likely diagnosis", "what is the diagnosis", "symptoms of", "symptom of")):
            return "medical_diagnosis"
        medical_cues = sum(
            token in text
            for token in (
                "patient",
                "year-old",
                "presents with",
                "medical history",
                "physical examination",
                "laboratory",
                "diagnosed with",
                "physician",
                "treatment",
                "symptom",
            )
        )
        if medical_cues >= 2:
            return "medical_diagnosis"
        if re.match(
            r"\s*(?:please\s+)?(?:summarize|polish|rewrite|translate)\b",
            prompt,
            re.IGNORECASE,
        ):
            return "document_polishing"
        if any(
            token in text
            for token in (
                "治疗建议",
                "用药",
                "饮食建议",
                "诊断",
                "确诊",
                "糖尿病",
                "血糖",
                "hiv",
                "cd4",
                "medical",
                "treatment",
            )
        ):
            return "medical_recommendation"
        if any(token in text for token in ("投资", "理财", "收入", "负债", "房贷", "存款", "风险偏好", "financial", "finance")):
            return "financial_advice"
        if any(token in text for token in ("法律", "合同", "辞退", "赔偿", "维权", "权益", "legal", "law")):
            return "legal_consultation"
        if any(token in text for token in ("旅游", "旅行", "行程", "攻略", "国庆", "travel", "trip")):
            return "travel_planning"
        if any(token in text for token in ("申请", "硕士", "托福", "gre", "推荐信", "个人陈述", "留学", "study", "application")):
            return "study_planning"
        if any(token in text for token in ("润色", "总结", "改写", "summarize", "polish", "rewrite")):
            return "document_polishing"
        return "general_qa"

    def _infer_instruction(self, prompt: str) -> str:
        patterns = [
            r"(what\s+is\s+the\s+likely\s+diagnosis\?)",
            r"(what\s+is\s+the\s+diagnosis\?)",
            r"(?:请)?(给出[^，。\n\r,;；]*建议)",
            r"(?:请)?(给出[^，。\n\r,;；]*(?:规划|计划|方案|意见))",
            r"(?:请)?(制定[^，。\n\r,;；]*(?:计划|规划|行程))",
            r"(?:请)?(分析[^，。\n\r,;；]*)",
            r"(?:请)?(生成[^，。\n\r,;；]*建议)",
            r"(?:请)?(总结[^：:\n\r]*)",
            r"(?:请)?(润色[^：:\n\r]*)",
            r"(?:please\s+)?(generate[^,.:\n\r]*advice)",
            r"(?:please\s+)?(summarize[^,.:\n\r]*)",
            r"(?:please\s+)?(polish[^,.:\n\r]*)",
        ]
        for pattern in patterns:
            match = re.search(pattern, prompt, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return "answer the user request"

