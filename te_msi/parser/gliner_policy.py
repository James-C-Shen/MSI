"""Conservative adaptive policy for invoking the optional GLiNER backend."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.schemas import InformationUnit, Task


@dataclass(frozen=True)
class GLiNERInvocationDecision:
    invoke: bool
    reason: str
    deterministic_unit_count: int
    precise_unit_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "invoked": self.invoke,
            "reason": self.reason,
            "deterministic_unit_count": self.deterministic_unit_count,
            "precise_unit_count": self.precise_unit_count,
        }


@dataclass
class AdaptiveGLiNERPolicy:
    """Skip NER only for prompts already covered by strong deterministic slots."""

    enabled: bool = True
    max_skip_prompt_chars: int = 1800

    broad_categories = {
        "background", "constraint", "content", "fact_pattern", "preference",
        "prompt_content", "prompt_context", "task_goal",
    }
    medical_evidence = {
        "diagnosis", "duration", "lab_result", "medical_history", "medication",
        "severity", "symptom", "vital_sign",
    }
    travel_evidence = {
        "attraction_preference", "budget", "city", "departure_time", "destination",
        "hotel_feature", "hotel_location_constraint", "route_destination", "route_origin",
        "travel_date", "trip_duration",
    }

    def decide(
        self,
        prompt: str,
        task: Task,
        deterministic_units: list[InformationUnit],
    ) -> GLiNERInvocationDecision:
        categories = [
            normalize_semantic_category(unit.semantic_category, text=unit.raw_content)
            for unit in deterministic_units
        ]
        precise_count = sum(category not in self.broad_categories for category in categories)
        base = {
            "deterministic_unit_count": len(deterministic_units),
            "precise_unit_count": precise_count,
        }
        if not self.enabled:
            return GLiNERInvocationDecision(True, "adaptive_policy_disabled", **base)
        if len(prompt) > self.max_skip_prompt_chars:
            return GLiNERInvocationDecision(True, "long_prompt_requires_ner", **base)
        if task.domain == "legal" or str(task.task_type).startswith("legal"):
            # Legal names and organizations remain the largest deterministic
            # recall gap; do not trade that recall for speed yet.
            return GLiNERInvocationDecision(True, "legal_recall_guard", **base)

        category_set = set(categories)
        if task.domain == "medical" or str(task.task_type).startswith("medical"):
            # Medical narratives have a long tail of drug, diagnosis and
            # symptom names.  Common rules improve candidates but are not a
            # safe completeness certificate, so preserve NER for recall.  The
            # exact MedicalTemplateParser fast path bypasses this method.
            return GLiNERInvocationDecision(True, "medical_recall_guard", **base)

        if task.domain == "travel" or str(task.task_type) in {"travel_planning", "tourism"}:
            evidence_count = sum(category in self.travel_evidence for category in categories)
            if "task_goal" in category_set and evidence_count >= 4:
                return GLiNERInvocationDecision(False, "travel_rules_sufficient", **base)
            return GLiNERInvocationDecision(True, "travel_rules_incomplete", **base)

        # Some open-chat datasets preserve a generic task label even when the
        # prompt itself is an explicit itinerary request.  Require both a
        # leading travel intent and rich deterministic slots; incidental words
        # such as "trip" inside a story or document must not trigger skipping.
        explicit_travel = re.match(
            r"\s*(?:please\s+)?(?:plan|create|write|build|suggest|recommend)\b[^.\n]{0,80}"
            r"\b(?:trip|travel|itinerary|holiday|vacation)\b",
            prompt,
            re.IGNORECASE,
        )
        inferred_travel_evidence = sum(category in self.travel_evidence for category in categories)
        if explicit_travel and "task_goal" in category_set and inferred_travel_evidence >= 4:
            return GLiNERInvocationDecision(False, "explicit_travel_rules_sufficient", **base)

        explicit_sensitive = category_set & {
            "address", "age", "budget", "email", "id_doc", "person_name", "phone",
        }
        if "task_goal" in category_set and len(explicit_sensitive) >= 2 and precise_count >= 5:
            return GLiNERInvocationDecision(False, "explicit_slots_sufficient", **base)
        return GLiNERInvocationDecision(True, "open_domain_recall_guard", **base)
