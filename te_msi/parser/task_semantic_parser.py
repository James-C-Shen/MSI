from __future__ import annotations

from te_msi.schemas import InformationUnit, Task


TASK_SCHEMA = {
    "medical_recommendation": {
        "required": {"disease", "lab_test", "symptom", "medication", "age_group", "task_goal", "疾病", "指标", "任务"},
        "optional": {"hospital", "time", "gender", "地点", "时间"},
        "unnecessary": {"name", "phone", "id_number", "exact_address", "姓名", "电话", "身份证号", "详细地址"},
    },
    "financial_advice": {
        "required": {"income", "debt", "expense", "asset", "risk_preference", "task_goal"},
        "optional": {"age_group", "region"},
        "unnecessary": {"name", "card_number", "phone", "exact_address"},
    },
}

SENSITIVITY = {
    "name": 0.95,
    "姓名": 0.95,
    "hospital": 0.75,
    "地点": 0.75,
    "disease": 0.95,
    "疾病": 0.95,
    "lab_test": 0.85,
    "指标": 0.85,
    "time": 0.40,
    "时间": 0.40,
    "task_goal": 0.10,
    "任务": 0.10,
    "prompt_content": 0.50,
    "内容": 0.50,
}

RARITY = {
    "name": 0.90,
    "姓名": 0.90,
    "hospital": 0.65,
    "地点": 0.65,
    "disease": 0.85,
    "疾病": 0.85,
    "lab_test": 0.70,
    "指标": 0.70,
    "time": 0.20,
    "时间": 0.20,
    "task_goal": 0.10,
    "任务": 0.10,
}


class RuleBasedTaskSemanticParser:
    def enrich(self, units: list[InformationUnit], task: Task) -> list[InformationUnit]:
        for unit in units:
            unit.role = self.infer_role(unit, task)
            unit.sensitivity = self.infer_sensitivity(unit, task)
            unit.task_dependency = self.infer_task_dependency(unit, task)
            unit.rarity = self.infer_rarity(unit, task)
        return units

    def infer_role(self, unit: InformationUnit, task: Task) -> str:
        if unit.category in {"name", "phone", "id_number", "姓名", "电话", "身份证号"}:
            return "identifier"
        if unit.category in TASK_SCHEMA.get(task.task_type, {}).get("required", set()):
            return "core_evidence" if unit.category not in {"task_goal", "任务"} else "task_goal"
        if unit.category in {"hospital", "time", "region", "地点", "时间", "区域"}:
            return "context"
        return "redundant_detail"

    def infer_task_dependency(self, unit: InformationUnit, task: Task) -> float:
        schema = TASK_SCHEMA.get(task.task_type, {})
        if unit.category in schema.get("required", set()):
            return 0.95
        if unit.category in schema.get("optional", set()):
            return 0.45
        if unit.category in schema.get("unnecessary", set()):
            return 0.05
        return 0.50

    def infer_sensitivity(self, unit: InformationUnit, task: Task) -> float:
        return SENSITIVITY.get(unit.category, 0.5)

    def infer_rarity(self, unit: InformationUnit, task: Task) -> float:
        return RARITY.get(unit.category, 0.5)
