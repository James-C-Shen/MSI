"""Rule-based policy library for TE-MSI action comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import ActionCandidate, AllocatedInformationUnit, AllocationPolicy
from te_msi.allocation.transforms import transform_information_unit


IDENTITY_CATEGORIES = {
    "person_name", "phone_number", "email_address", "id_doc",
    "account_number", "address", "username",
}
BASELINE_CONTEXT_CATEGORIES = {
    "task_goal", "prompt_context", "holding_slot",
}


def _category(unit: dict[str, Any]) -> str:
    return normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
        text=str(unit.get("raw_content", unit.get("text", "")) or ""),
    )


def _dependency(unit: dict[str, Any]) -> float:
    return float(unit.get("task_dependency", unit.get("dependency", 0.0)) or 0.0)


def _privacy(unit: dict[str, Any]) -> float:
    return float(unit.get("privacy_risk", 0.0) or 0.0)


def _is_baseline_entity(unit: dict[str, Any]) -> bool:
    """Use source baseline flags when present, otherwise classify parser IUs conservatively."""
    metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
    if "baseline_entity" in metadata:
        return bool(metadata["baseline_entity"])
    return _category(unit) not in BASELINE_CONTEXT_CATEGORIES


@dataclass
class BaseRulePolicy:
    name: str = "base"

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        raise NotImplementedError


class BootstrapPolicyWrapper(BaseRulePolicy):
    def __init__(self) -> None:
        super().__init__("bootstrap")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del task
        category = _category(unit)
        dependency = _dependency(unit)
        if category in IDENTITY_CATEGORIES:
            return "local"
        if category == "task_goal":
            return "disclose"
        if dependency >= 0.70:
            return "disclose"
        if dependency >= 0.35:
            return "obfuscate"
        return "local"


class AllDisclosePolicy(BaseRulePolicy):
    def __init__(self) -> None:
        super().__init__("all_disclose")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del unit, task
        return "disclose"


class PrivacyFirstPolicy(BaseRulePolicy):
    def __init__(self) -> None:
        super().__init__("privacy_first")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del task
        category = _category(unit)
        dependency = _dependency(unit)
        privacy = _privacy(unit)
        if category in IDENTITY_CATEGORIES:
            return "local"
        if category == "task_goal":
            return "disclose"
        if category == "negated_medical_history":
            return "obfuscate"
        if category == "symptom":
            return "abstract" if dependency >= 0.70 else "local"
        if category in {"lab_result", "vital_sign", "age"}:
            return "obfuscate"
        if category == "gender":
            return "local"
        if category in {"medical_history", "diagnosis", "suspected_diagnosis"}:
            return "abstract"
        if privacy >= 0.70:
            return "local"
        if dependency >= 0.70:
            return "abstract"
        if dependency >= 0.35:
            return "obfuscate"
        return "local"


class UtilityFirstPolicy(BaseRulePolicy):
    def __init__(self) -> None:
        super().__init__("utility_first")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del task
        category = _category(unit)
        if category in IDENTITY_CATEGORIES:
            return "local"
        if category == "task_goal":
            return "disclose"
        if category == "negated_medical_history":
            return "obfuscate"
        return "disclose" if _dependency(unit) >= 0.35 else "local"


class AbstractClinicalPolicy(BaseRulePolicy):
    def __init__(self) -> None:
        super().__init__("abstract_clinical")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del task
        category = _category(unit)
        dependency = _dependency(unit)
        if category in IDENTITY_CATEGORIES:
            return "local"
        if category == "task_goal":
            return "disclose"
        if category in {"age", "gender", "negated_medical_history", "lab_result", "vital_sign", "duration", "severity"}:
            return "obfuscate"
        if category in {"symptom", "medical_history", "diagnosis", "suspected_diagnosis"}:
            return "abstract"
        if dependency >= 0.70:
            return "abstract"
        if dependency >= 0.35:
            return "obfuscate"
        return "local"


class OperationalizeAbstractPolicy(BaseRulePolicy):
    """Reproduce the baseline's entity-level abstract transformation."""

    def __init__(self) -> None:
        super().__init__("operationalize_abstract")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del task
        if _is_baseline_entity(unit):
            return "abstract"
        return "disclose"


class OperationalizeRedactPolicy(BaseRulePolicy):
    """Reproduce the baseline's entity-level redact transformation."""

    def __init__(self) -> None:
        super().__init__("operationalize_redact")

    def select_action(self, unit: dict[str, Any], task: dict[str, Any]) -> str:
        del task
        if _is_baseline_entity(unit):
            return "obfuscate"
        return "disclose"


def _candidate_for_action(candidates: list[ActionCandidate], action: InformationAction) -> ActionCandidate | None:
    for candidate in candidates:
        if candidate.action == action:
            return candidate
    return None


def _fallback_candidate(unit: dict[str, Any], action: InformationAction) -> ActionCandidate:
    result = transform_information_unit(unit, action.value)
    return ActionCandidate(
        unit_id=str(unit.get("id", unit.get("uid", ""))),
        action=action,
        transformed_content=result.content,
        visible_to_cloud=result.visible_to_cloud,
        metadata={"transform": result.metadata},
    )


def build_policy_from_rule(
    policy: BaseRulePolicy,
    task: dict[str, Any],
    units: list[dict[str, Any]],
    candidates: dict[str, list[ActionCandidate]],
) -> AllocationPolicy:
    allocated_units: list[AllocatedInformationUnit] = []
    for unit in units:
        unit_id = str(unit.get("id", unit.get("uid", "")))
        action = InformationAction(policy.select_action(unit, task))
        candidate = _candidate_for_action(candidates.get(unit_id, []), action) or _fallback_candidate(unit, action)
        metadata = {
            "source_unit": dict(unit),
            "rule_policy_name": policy.name,
            "selected_action_reason": f"{policy.name}:{action.value}",
        }
        if "transform" in candidate.metadata:
            metadata["transform"] = candidate.metadata["transform"]
        allocated_units.append(
            AllocatedInformationUnit(
                unit_id=unit_id,
                raw_content=str(unit.get("raw_content", unit.get("text", ""))),
                semantic_category=_category(unit),
                privacy_risk=_privacy(unit),
                task_dependency=_dependency(unit),
                action=action,
                transformed_content=candidate.transformed_content,
                visible_to_cloud=candidate.visible_to_cloud,
                span=unit.get("span"),
                metadata=metadata,
                mention_id=str(unit.get("mention_id") or unit_id),
                entity_group_id=str(unit.get("entity_group_id") or unit_id),
            )
        )
    return AllocationPolicy(
        name=policy.name,
        allocated_units=allocated_units,
        metadata={
            "policy_type": "rule_based",
            "policy_name": policy.name,
            "entity_action_conflicts": [],
        },
    )


def get_default_policies() -> list[BaseRulePolicy]:
    return [
        BootstrapPolicyWrapper(),
        AllDisclosePolicy(),
        PrivacyFirstPolicy(),
        UtilityFirstPolicy(),
        AbstractClinicalPolicy(),
    ]


def get_operationalize_policies() -> list[BaseRulePolicy]:
    """Return policies that mirror Operationalize-Data-Minimization."""
    return [OperationalizeAbstractPolicy(), OperationalizeRedactPolicy()]
