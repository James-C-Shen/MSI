from __future__ import annotations

import re

from msi_platform.models import InformationUnit


class RuleBasedPromptParser:
    """Deterministic parser for early MSI experiments."""

    _known_diseases = ("HIV", "糖尿病", "高血压", "肺炎", "乙肝")

    def parse(self, prompt: str) -> list[InformationUnit]:
        text = prompt.strip()
        units: list[InformationUnit] = []

        patient = self._match_patient_identity(text)
        if patient:
            units.append(self._unit(len(units), "patient_identity", patient, 0.05, 0.95))

        institution = self._match_institution(text)
        if institution:
            units.append(self._unit(len(units), "medical_institution", institution, 0.10, 0.70))

        disease = self._match_disease(text)
        if disease:
            units.append(self._unit(len(units), "disease", disease, 0.45, 0.35))

        lab = self._match_lab_indicator(text)
        if lab:
            units.append(self._unit(len(units), "lab_indicator", lab, 0.35, 0.25))

        goal = self._match_task_goal(text)
        if goal:
            units.append(self._unit(len(units), "task_goal", goal, 0.25, 0.05))

        if not units:
            units.append(self._unit(0, "task_goal", text, 0.5, 0.1))
        return units

    def _unit(
        self,
        index: int,
        category: str,
        text: str,
        task_utility: float,
        privacy_risk: float,
    ) -> InformationUnit:
        return InformationUnit(
            unit_id=f"u{index + 1}",
            category=category,
            text=text,
            task_utility=task_utility,
            privacy_risk=privacy_risk,
        )

    def _match_patient_identity(self, text: str) -> str | None:
        match = re.search(r"^([\u4e00-\u9fa5]{2,4}?)(?=昨天|今天|在|确诊)", text)
        return match.group(1) if match else None

    def _match_institution(self, text: str) -> str | None:
        match = re.search(r"在([^，。；,;]*?(?:医院|诊所|卫生院))", text)
        return match.group(1) if match else None

    def _match_disease(self, text: str) -> str | None:
        for disease in self._known_diseases:
            if disease in text:
                return disease
        match = re.search(r"确诊([^，。；,;]+)", text)
        return match.group(1).strip() if match else None

    def _match_lab_indicator(self, text: str) -> str | None:
        match = re.search(r"([A-Za-z][A-Za-z0-9_-]*\s*=\s*[0-9.]+)", text)
        return match.group(1).replace(" ", "") if match else None

    def _match_task_goal(self, text: str) -> str | None:
        match = re.search(r"(?:请根据[^，。；,;]*|请)?(生成[^，。；,;]*建议)", text)
        if match:
            return match.group(1)
        if text.startswith("请"):
            return text.rstrip("。")
        return None
