from __future__ import annotations

from te_msi.schemas import InformationUnit, Task


class RuleBasedAbstractor:
    def transform(self, unit: InformationUnit, task: Task) -> str:
        if unit.abstract_text:
            return unit.abstract_text
        if unit.category in {"name", "姓名"}:
            return "a patient"
        if unit.category in {"hospital", "地点"}:
            return "tertiary hospital" if ("Union" in unit.text or "协和" in unit.text) else "medical institution"
        if unit.category in {"time", "时间"}:
            return "recently"
        if unit.category in {"disease", "疾病"}:
            return "infectious disease" if unit.text.lower() == "hiv" else "disease"
        if unit.category in {"lab_test", "指标"}:
            return self._abstract_lab(unit.text)
        return unit.text

    def _abstract_lab(self, text: str) -> str:
        normalized = text.replace(" ", "")
        if normalized.upper().startswith("CD4="):
            try:
                value = float(normalized.split("=", 1)[1])
            except ValueError:
                return "CD4 test result"
            return "low CD4 count" if value < 200 else "CD4 test result"
        return "lab test result"
