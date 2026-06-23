from __future__ import annotations

from te_msi.schemas import InformationUnit, Task


class RuleBasedAbstractor:
    def transform(self, unit: InformationUnit, task: Task) -> str:
        if unit.abstract_text:
            return unit.abstract_text
        if unit.category == "name":
            return "a patient"
        if unit.category == "hospital":
            return "tertiary hospital" if "Union" in unit.text else "medical institution"
        if unit.category == "time":
            return "recently"
        if unit.category == "disease":
            return "infectious disease" if unit.text.lower() == "hiv" else "disease"
        if unit.category == "lab_test":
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

