from __future__ import annotations

from te_msi.schemas import InformationUnit, Task


class RuleBasedObfuscator:
    def transform(self, unit: InformationUnit, task: Task) -> str:
        if unit.obfuscated_text:
            return unit.obfuscated_text
        if unit.category in {"disease", "疾病"}:
            return "immune_system_disease" if unit.text.lower() == "hiv" else "disease_group"
        if unit.category in {"lab_test", "指标"}:
            normalized = unit.text.replace(" ", "")
            if normalized.upper().startswith("CD4="):
                try:
                    value = float(normalized.split("=", 1)[1])
                except ValueError:
                    return "CD4_range_unknown"
                return "CD4<200" if value < 200 else "CD4>=200"
            return "lab_value_range"
        if unit.category in {"hospital", "地点"}:
            return "hospital_region"
        if unit.category in {"time", "时间"}:
            return "recent_time"
        return "masked_value"
