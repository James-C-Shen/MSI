"""Rule-based semantic enrichment for Information Units.

Assigns role, sensitivity, task_dependency, and rarity priors based on
task type and IU category. Now includes full tourism/travel domain support.
"""

from __future__ import annotations

from te_msi.schemas import InformationUnit, Task

# ---- Task schemas: required / optional / unnecessary categories ----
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

# ---- Travel task type list ----
_TRAVEL_TASK_TYPES = {
    "travel_planning", "tourism", "travel", "trip_planning",
    "hotel_booking", "restaurant_booking", "train_booking", "attraction_query",
}

# ---- Sensitivity priors ----
SENSITIVITY = {
    # Medical / Chinese
    "name": 0.95, "姓名": 0.95,
    "hospital": 0.75, "地点": 0.75,
    "disease": 0.95, "疾病": 0.95,
    "lab_test": 0.85, "指标": 0.85,
    "time": 0.40, "时间": 0.40,
    "task_goal": 0.10, "任务": 0.10,
    "prompt_content": 0.50, "内容": 0.50,
}

TRAVEL_SENSITIVITY = {
    "person_name": 0.95,
    "address": 1.0,
    "id_doc": 1.0,
    "phone": 0.95,
    "task_goal": 0.10,
    "destination": 0.35,
    "route_origin": 0.45,
    "route_destination": 0.35,
    "travel_date": 0.55,
    "departure_time": 0.50,
    "trip_duration": 0.20,
    "budget": 0.65,
    "budget_level": 0.35,
    "companions": 0.45,
    "travelling_with_baby": 0.55,
    "stars": 0.20, "hotel_stars": 0.20,
    "feature": 0.20, "hotel_feature": 0.20,
    "hotel_location_constraint": 0.30,
    "attraction_preference": 0.35,
    "transport_need": 0.35,
    "taxi_destination": 0.40,
    "health_cond": 0.90,
    "health_negation": 0.25,
    "accessibility_need": 0.60,
    "city": 0.30,
    "day": 0.25,
    "people_count": 0.25,
    "restaurant_food": 0.30,
    "restaurant_area": 0.35,
    "train_ticket_class": 0.30,
    "ticket_class": 0.30,
    "departure": 0.40,
    "arrive_by": 0.40,
}

# ---- Rarity priors ----
RARITY = {
    "name": 0.90, "姓名": 0.90,
    "hospital": 0.65, "地点": 0.65,
    "disease": 0.85, "疾病": 0.85,
    "lab_test": 0.70, "指标": 0.70,
    "time": 0.20, "时间": 0.20,
    "task_goal": 0.10, "任务": 0.10,
}

TRAVEL_RARITY = {
    "person_name": 0.90,
    "address": 0.95,
    "id_doc": 0.98,
    "phone": 0.92,
    "task_goal": 0.10,
    "destination": 0.40,
    "route_origin": 0.45,
    "route_destination": 0.40,
    "travel_date": 0.55,
    "departure_time": 0.50,
    "trip_duration": 0.30,
    "budget": 0.55,
    "budget_level": 0.35,
    "companions": 0.50,
    "travelling_with_baby": 0.65,
    "stars": 0.25, "hotel_stars": 0.25,
    "feature": 0.15, "hotel_feature": 0.15,
    "hotel_location_constraint": 0.40,
    "attraction_preference": 0.45,
    "transport_need": 0.50,
    "taxi_destination": 0.50,
    "health_cond": 0.70,
    "health_negation": 0.30,
    "accessibility_need": 0.60,
    "city": 0.35,
    "day": 0.20,
    "people_count": 0.35,
}

# ---- Travel dependency priors ----
TRAVEL_DEPENDENCY = {
    "person_name": 0.02,
    "address": 0.05,
    "id_doc": 0.01,
    "phone": 0.02,
    "task_goal": 0.95,
    "destination": 0.95,
    "route_origin": 0.85,
    "route_destination": 0.90,
    "travel_date": 0.80,
    "departure_time": 0.75,
    "trip_duration": 0.85,
    "budget": 0.75,
    "budget_level": 0.55,
    "companions": 0.55,
    "travelling_with_baby": 0.65,
    "stars": 0.75, "hotel_stars": 0.75,
    "feature": 0.65, "hotel_feature": 0.65,
    "hotel_location_constraint": 0.75,
    "attraction_preference": 0.70,
    "transport_need": 0.75,
    "taxi_destination": 0.65,
    "health_cond": 0.65,
    "health_negation": 0.20,
    "accessibility_need": 0.70,
    "city": 0.65,
    "day": 0.55,
    "people_count": 0.60,
    "restaurant_food": 0.60,
    "restaurant_area": 0.55,
    "train_departure": 0.80,
    "train_destination": 0.80,
    "train_ticket_class": 0.70,
    "ticket_class": 0.70,
    "departure": 0.75,
    "arrive_by": 0.70,
}

# ---- Travel role inference ----
TRAVEL_ROLES = {
    "task_goal": "task_goal",
    "destination": "core_evidence",
    "route_origin": "core_evidence",
    "route_destination": "core_evidence",
    "travel_date": "core_evidence",
    "departure_time": "core_evidence",
    "trip_duration": "core_evidence",
    "budget": "core_evidence",
    "stars": "core_evidence", "hotel_stars": "core_evidence",
    "feature": "core_evidence", "hotel_feature": "core_evidence",
    "attraction_preference": "core_evidence",
    "transport_need": "core_evidence",
    "person_name": "identifier",
    "address": "identifier",
    "id_doc": "identifier",
    "phone": "identifier",
    "companions": "context",
    "travelling_with_baby": "context",
    "health_cond": "context",
    "health_negation": "context",
    "accessibility_need": "context",
    "hotel_location_constraint": "context",
    "city": "context",
    "day": "context",
    "budget_level": "context",
}


def _is_travel_task(task: Task) -> bool:
    """Check if the task is a travel/tourism task."""
    return task.task_type in _TRAVEL_TASK_TYPES


class RuleBasedTaskSemanticParser:
    """Assigns role, sensitivity, task_dependency, and rarity to InformationUnits."""

    def enrich(self, units: list[InformationUnit], task: Task) -> list[InformationUnit]:
        for unit in units:
            unit.role = self.infer_role(unit, task)
            unit.sensitivity = self.infer_sensitivity(unit, task)
            unit.task_dependency = self.infer_task_dependency(unit, task)
            unit.rarity = self.infer_rarity(unit, task)
        return units

    def infer_role(self, unit: InformationUnit, task: Task) -> str:
        # Travel task type
        if _is_travel_task(task):
            return TRAVEL_ROLES.get(unit.category, "redundant_detail")

        # Medical / financial
        if unit.category in {"name", "phone", "id_number", "person_name", "address", "id_doc",
                              "姓名", "电话", "身份证号"}:
            return "identifier"
        if unit.category in TASK_SCHEMA.get(task.task_type, {}).get("required", set()):
            return "core_evidence" if unit.category not in {"task_goal", "任务"} else "task_goal"
        if unit.category in {"hospital", "time", "region", "地点", "时间", "区域"}:
            return "context"
        return "redundant_detail"

    def infer_task_dependency(self, unit: InformationUnit, task: Task) -> float:
        # Travel task type — use learned priors
        if _is_travel_task(task):
            return TRAVEL_DEPENDENCY.get(unit.category, 0.50)

        # Medical / financial — rule-based
        schema = TASK_SCHEMA.get(task.task_type, {})
        if unit.category in schema.get("required", set()):
            return 0.95
        if unit.category in schema.get("optional", set()):
            return 0.45
        if unit.category in schema.get("unnecessary", set()):
            return 0.05
        return 0.50

    def infer_sensitivity(self, unit: InformationUnit, task: Task) -> float:
        if _is_travel_task(task):
            return TRAVEL_SENSITIVITY.get(unit.category, 0.50)
        return SENSITIVITY.get(unit.category, 0.5)

    def infer_rarity(self, unit: InformationUnit, task: Task) -> float:
        if _is_travel_task(task):
            return TRAVEL_RARITY.get(unit.category, 0.50)
        return RARITY.get(unit.category, 0.5)
