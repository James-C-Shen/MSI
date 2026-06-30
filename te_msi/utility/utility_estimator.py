from __future__ import annotations

from te_msi.schemas import CloudObservation, Task


class RuleBasedUtilityEstimator:
    def predict(self, task: Task, observation: CloudObservation) -> float:
        text = observation.text.lower()
        if task.task_type == "medical_recommendation":
            score = 0.0
            if any(token in text for token in ("hiv", "immune_system_disease")):
                score += 0.40
            elif "infectious disease" in text:
                score += 0.15
            if any(token in text for token in ("cd4", "lab test", "low cd4")):
                score += 0.35
            if "treatment" in text or "advice" in text or "治疗建议" in text:
                score += 0.25
            return min(1.0, score)
        return min(1.0, 0.2 * len(observation.processed_units))
