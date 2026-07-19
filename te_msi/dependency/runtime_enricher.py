"""Runtime enrichment from parsed Information Units to TE-MSI scores.

The parser deliberately emits structure only. This module is the boundary
where privacy risk and task dependency are attached before Fast-TIE and action
search consume the units.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from te_msi.dependency.category_normalizer import normalize_iu_category
from te_msi.dependency.post_calibration import apply_post_inference_calibration_with_debug
from te_msi.privacy.privacy_risk import estimate_privacy_risk
from te_msi.router.model_registry import DomainModelConfig, ensure_checkpoint_exists, get_domain_config
from te_msi.schemas import InformationUnit, Task


MEDICAL_PRIOR = {
    "task_goal": 0.95,
    "symptom": 0.80,
    "diagnosis": 0.80,
    "medical_history": 0.65,
    "negated_medical_history": 0.40,
    "medication": 0.60,
    "allergy": 0.65,
    "lab_result": 0.80,
    "vital_sign": 0.70,
    "age": 0.35,
    "gender": 0.20,
    "person_name": 0.05,
}

TRAVEL_PRIOR = {
    "task_goal": 0.95,
    "destination": 0.95,
    "route_origin": 0.85,
    "route_destination": 0.90,
    "travel_date": 0.80,
    "duration": 0.85,
    "budget": 0.75,
    "companion": 0.55,
    "health_cond": 0.65,
    "person_name": 0.02,
    "phone_number": 0.02,
    "email_address": 0.02,
    "address": 0.05,
}


def _unit_to_object(unit: dict[str, Any], task: Task) -> InformationUnit:
    span = unit.get("span")
    start = int(span[0]) if isinstance(span, (list, tuple)) and len(span) == 2 and span[0] is not None else None
    end = int(span[1]) if isinstance(span, (list, tuple)) and len(span) == 2 and span[1] is not None else None
    metadata = dict(unit.get("metadata") or {})
    if unit.get("source") and "source" not in metadata:
        metadata["source"] = unit["source"]
    category = normalize_iu_category(
        str(unit.get("semantic_category", unit.get("category", "unknown"))),
        str(unit.get("raw_content", unit.get("text", ""))),
        task_type=task.task_type,
        domain=task.domain,
    )
    return InformationUnit(
        uid=str(unit.get("id", unit.get("uid", ""))),
        text=str(unit.get("raw_content", unit.get("text", ""))),
        category=category,
        role=unit.get("role"),
        sensitivity=float(unit.get("privacy_risk", 0.0) or 0.0),
        task_dependency=float(unit.get("task_dependency", unit.get("dependency", 0.0)) or 0.0),
        start=start,
        end=end,
        metadata=metadata,
    )


def _fallback_dependency(unit: InformationUnit, task: Task, dataset: str) -> float:
    category = str(unit.category).lower()
    role = str(unit.role or "").lower()
    if category == "task_goal" or role == "task_goal":
        return 0.95
    if category == "holding_slot" or role == "target_slot":
        return 0.95
    if task.domain == "medical" or task.task_type == "medical_diagnosis":
        return MEDICAL_PRIOR.get(category, 0.45)
    if task.domain == "travel" or task.task_type == "travel_planning":
        return TRAVEL_PRIOR.get(category, 0.45)
    if dataset == "casehold" or task.domain == "legal":
        if category in {"legal_rule", "legal_reasoning", "statutory_definition", "statutory_provision"}:
            return 0.80
        if category in {"case_citation", "statute_citation", "section_reference", "fact_pattern"}:
            return 0.65
        if category in {"person_name", "legal_party", "organization"}:
            return 0.10
        return 0.45
    if role in {"core_evidence", "reasoning_evidence", "factual_context"}:
        return 0.70
    if category in {"constraint", "preference", "prompt_context"}:
        return 0.60
    if category in {"person_name", "phone_number", "email_address", "address", "id_doc"}:
        return 0.05
    return 0.45


def _fallback_role(unit: InformationUnit, task: Task, dataset: str) -> str:
    if unit.role:
        return str(unit.role)
    category = str(unit.category).lower()
    if category == "task_goal":
        return "task_goal"
    if category == "holding_slot":
        return "target_slot"
    if dataset == "casehold" or task.domain == "legal":
        if category in {"legal_rule", "legal_reasoning", "statutory_definition", "statutory_provision", "case_citation", "statute_citation"}:
            return "reasoning_evidence"
        return "factual_context"
    if task.domain == "medical" or task.task_type == "medical_diagnosis":
        return "reasoning_evidence"
    if task.domain == "travel" or task.task_type == "travel_planning":
        return "core_evidence"
    return "factual_context"


@dataclass
class RuntimeDependencyEnricher:
    """Attach privacy risk and dependency scores after actual IU parsing."""

    checkpoint_dir: str = "checkpoints"
    backbone_path: str = ""
    device: str = "cpu"
    mode: str = "learned_or_prior"
    model_manager: Any | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"learned_or_prior", "learned", "prior"}:
            raise ValueError("mode must be learned_or_prior, learned, or prior")
        self.model_load_count = 0
        self.learned_domains: set[str] = set()
        self.prior_domains: set[str] = set()
        self.fallback_reasons: list[str] = []

    def _domain_config(self, task: Task) -> DomainModelConfig | None:
        domain = self._resolved_domain(task)
        if domain not in {"medical", "travel", "legal", "open_dialogue"}:
            return None
        config = get_domain_config(domain, checkpoint_dir=self.checkpoint_dir)
        if not Path(config.checkpoint_path).exists():
            return None
        return config

    @staticmethod
    def _resolved_domain(task: Task) -> str:
        explicit = str(task.domain or "").lower()
        if task.task_type == "open_ended_chat" and explicit in {"", "general", "open", "open_domain"}:
            return "open_dialogue"
        if explicit:
            return explicit
        if task.task_type == "medical_diagnosis":
            return "medical"
        if task.task_type == "travel_planning":
            return "travel"
        if task.task_type == "legal_holding_selection":
            return "legal"
        if task.task_type == "open_ended_chat":
            return "open_dialogue"
        return ""

    def _get_manager(self):
        if self.model_manager is None:
            from te_msi.router.model_manager import DependencyModelManager

            if not self.backbone_path:
                raise ValueError("A dependency backbone path is required for learned enrichment")
            self.model_manager = DependencyModelManager(self.backbone_path, device=self.device)
        return self.model_manager

    def enrich(
        self,
        task_dict: dict[str, Any],
        prompt: str,
        units: list[dict[str, Any]],
        dataset: str = "",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        task = Task(
            task_id=str(task_dict.get("task_id", "runtime")),
            task_type=str(task_dict.get("task_type", "general_qa")),
            instruction=str(task_dict.get("instruction", "answer the user request")),
            domain=task_dict.get("domain"),
            utility_threshold=float(task_dict.get("utility_threshold", 0.8)),
            metadata=dict(task_dict.get("metadata") or {}),
        )
        resolved_domain = self._resolved_domain(task)
        if resolved_domain and (not task.domain or str(task.domain).lower() in {"general", "open", "open_domain"}):
            task.domain = resolved_domain
            task_dict["domain"] = resolved_domain
        objects = [_unit_to_object(unit, task) for unit in units]
        config = self._domain_config(task)
        backend = "rule_prior"
        calibration_debug: list[dict[str, Any]] = []
        scores: list[float] | None = None

        if self.mode != "prior" and config is not None:
            try:
                ensure_checkpoint_exists(config)
                manager = self._get_manager()
                predicted, _ = manager.predict(config, task, objects)
                scores = [float(value) for value in predicted.detach().cpu().tolist()]
                self.model_load_count = int(getattr(manager, "model_load_count", self.model_load_count))
                self.learned_domains.add(config.domain)
                backend = "learned_dependency_model"
            except Exception as exc:
                if self.mode == "learned":
                    raise
                self.fallback_reasons.append(f"{task.domain}:{type(exc).__name__}:{exc}")
        elif self.mode == "learned" and config is None:
            raise ValueError(f"No learned dependency checkpoint is available for domain={task.domain!r}")

        enriched: list[dict[str, Any]] = []
        for index, (original, obj) in enumerate(zip(units, objects)):
            category = obj.category
            risk = max(
                float(original.get("privacy_risk", 0.0) or 0.0),
                estimate_privacy_risk(category, obj.text, task_type=task.task_type, domain=task.domain),
            )
            raw_dependency = scores[index] if scores is not None else _fallback_dependency(obj, task, dataset)
            dependency, debug = apply_post_inference_calibration_with_debug(
                category,
                raw_dependency,
                prompt=prompt,
                task_type=task.task_type,
                domain=task.domain,
            )
            calibration_debug.append(debug)
            metadata = dict(original.get("metadata") or {})
            metadata["dependency_enrichment"] = {
                "backend": backend,
                "domain": task.domain,
                "checkpoint": config.checkpoint_path if config is not None else None,
                "raw_dependency": round(raw_dependency, 4),
            }
            payload = dict(original)
            payload.update(
                {
                    "semantic_category": category,
                    "role": original.get("role") or _fallback_role(obj, task, dataset),
                    "privacy_risk": round(float(risk), 4),
                    "task_dependency": round(float(dependency), 4),
                    "dependency": round(float(dependency), 4),
                    "metadata": metadata,
                }
            )
            enriched.append(payload)
        if backend == "rule_prior":
            self.prior_domains.add(str(task.domain or dataset or "generic"))
        return enriched, {
            "backend": backend,
            "domain": task.domain,
            "checkpoint": config.checkpoint_path if config is not None else None,
            "model_load_count": self.model_load_count,
            "calibration": calibration_debug,
        }
