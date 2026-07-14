"""Fast-TIE v1 lightweight task-aware exposure aggregation."""

from __future__ import annotations

import math
from typing import Any

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation
from te_msi.categories import (
    normalize_information_units,
    normalize_semantic_category,
    summarize_category_normalization,
)
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.direct_visibility import estimate_direct_visibility
from te_msi.exposure.entity_direct import aggregate_entity_direct_exposure, compare_mention_entity_exposure
from te_msi.exposure.indirect_inference import estimate_indirect_inference
from te_msi.exposure.joint_exposure import estimate_joint_exposure
from te_msi.exposure.metadata_exposure import estimate_metadata_exposure
from te_msi.exposure.recoverability import estimate_fast_recoverability
from te_msi.exposure.schemas import ExposureResult, UnitExposureFeatures
from te_msi.exposure.semantic_preservation import (
    SemanticSimilarityBackend,
    SentenceTransformerSimilarityBackend,
    estimate_semantic_preservation,
)
from te_msi.exposure.utils import clamp, safe_float
from te_msi.parser.entity_grouping import assign_entity_groups


VALID_ACTIONS = {"local", "abstract", "obfuscate", "retain"}
ESTIMATOR_TYPE = "lightweight_task_aware_exposure_surrogate"


def combine_unit_exposure(
    action: str,
    direct_visibility: float,
    recoverability: float,
    semantic_preservation: float,
    indirect_inference: float,
    config: FastTIEConfig,
) -> float:
    if action == "local":
        return clamp(indirect_inference)
    weighted = (
        config.alpha_visibility * clamp(direct_visibility)
        + config.alpha_recoverability * clamp(recoverability)
        + config.alpha_semantic * clamp(semantic_preservation)
        + config.alpha_inference * clamp(indirect_inference)
    )
    return clamp(max(clamp(direct_visibility), weighted))


def _allocation_dict(value: dict[str, Any] | AllocationPolicy) -> dict[str, Any]:
    return value.to_dict() if isinstance(value, AllocationPolicy) else value


def _observation_dict(value: dict[str, Any] | CloudObservation) -> dict[str, Any]:
    return value.to_dict() if isinstance(value, CloudObservation) else value


def _unit_id(unit: dict[str, Any]) -> str:
    return str(unit.get("id", unit.get("uid", unit.get("unit_id", ""))))


def _category(unit: dict[str, Any]) -> str:
    return normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
        text=str(unit.get("raw_content", unit.get("text", "")) or ""),
    )


def _candidate_dict(candidate: Any) -> dict[str, Any]:
    if hasattr(candidate, "to_dict"):
        return candidate.to_dict()
    return dict(candidate)


class FastTIEEstimator:
    def __init__(
        self,
        config: FastTIEConfig | None = None,
        semantic_backend: SemanticSimilarityBackend | None = None,
    ) -> None:
        self.config = config or FastTIEConfig()
        self.config.validate()
        if semantic_backend is not None:
            self.semantic_backend = semantic_backend
        elif self.config.enable_semantic_embeddings and self.config.embedding_model_path:
            self.semantic_backend = SentenceTransformerSimilarityBackend(self.config.embedding_model_path, device="cpu")
        else:
            self.semantic_backend = None

    def preload(self) -> None:
        """Eagerly load the optional semantic backend for visible startup progress."""
        if self.semantic_backend is None:
            return
        if hasattr(self.semantic_backend, "preload"):
            self.semantic_backend.preload()
            return
        # Compatibility with the project's newer MiniLM backend, which keeps
        # lazy loading behind _ensure_loaded() while it is being integrated.
        if hasattr(self.semantic_backend, "_ensure_loaded"):
            self.semantic_backend._ensure_loaded()
            return
        if hasattr(self.semantic_backend, "_load"):
            self.semantic_backend._load()

    def estimate(
        self,
        task: dict[str, Any],
        information_units: list[dict[str, Any]],
        allocation_policy: dict[str, Any] | AllocationPolicy,
        cloud_observation: dict[str, Any] | CloudObservation,
        minimal_cloud_request: str,
    ) -> ExposureResult:
        allocation = _allocation_dict(allocation_policy)
        requested_aggregation_level = self.config.exposure_aggregation_level
        observation = _observation_dict(cloud_observation)
        normalized_units = normalize_information_units(
            information_units,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
            copy_units=True,
        )
        assign_entity_groups(
            normalized_units,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
        )
        category_summary = summarize_category_normalization(normalized_units)
        source_by_id = {_unit_id(unit): dict(unit) for unit in normalized_units}
        allocated_list = allocation.get("allocated_units", [])
        assign_entity_groups(
            allocated_list,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
        )
        allocated_by_id = {str(unit.get("unit_id", unit.get("id", ""))): dict(unit) for unit in allocated_list}
        ordered_ids = list(source_by_id)
        ordered_ids.extend(unit_id for unit_id in allocated_by_id if unit_id not in source_by_id)
        warnings: list[str] = []
        if requested_aggregation_level == "entity":
            warnings.append("entity_total_aggregation_not_implemented_using_mention")
        prepared: list[dict[str, Any]] = []
        base_features: list[dict[str, Any]] = []

        for unit_id in ordered_ids:
            source = source_by_id.get(unit_id)
            allocated = allocated_by_id.get(unit_id)
            if source is None:
                source = dict(allocated or {})
                source["id"] = unit_id
                warnings.append(f"missing_source_unit:{unit_id}")
            if allocated is None:
                warnings.append(f"missing_allocated_unit:{unit_id}")
                allocated = {
                    "unit_id": unit_id,
                    "raw_content": source.get("raw_content"),
                    "semantic_category": _category(source),
                    "action": "local",
                    "transformed_content": None,
                    "visible_to_cloud": False,
                    "metadata": {},
                }
            if source.get("raw_content") is None and allocated.get("raw_content") is None:
                warnings.append(f"missing_raw_content:{unit_id}")
            raw_content = source.get("raw_content", allocated.get("raw_content"))
            if source.get("privacy_risk") is None and allocated.get("privacy_risk") is None:
                warnings.append(f"missing_privacy_risk:{unit_id}")
            privacy_risk = safe_float(source.get("privacy_risk", allocated.get("privacy_risk", 0.5)), 0.5)
            dependency_value = source.get(
                "task_dependency",
                source.get("dependency", allocated.get("task_dependency", 0.5)),
            )
            if (
                source.get("task_dependency") is None
                and source.get("dependency") is None
                and allocated.get("task_dependency") is None
            ):
                warnings.append(f"missing_task_dependency:{unit_id}")
            task_dependency = safe_float(dependency_value, 0.5)
            action_value = allocated.get("action", "local")
            action = str(getattr(action_value, "value", action_value) or "local")
            if action not in VALID_ACTIONS:
                warnings.append(f"unknown_action:{unit_id}")
                action = "local"
            visible = bool(allocated.get("visible_to_cloud", action != "local")) and action != "local"
            transformed = allocated.get("transformed_content")
            if visible and transformed is None:
                transformed = ""
                warnings.append(f"missing_transformed_content:{unit_id}")
            source = {
                **source,
                "id": unit_id,
                "raw_content": raw_content,
                "semantic_category": _category(source),
                "privacy_risk": privacy_risk,
                "task_dependency": task_dependency,
                "mention_id": source.get("mention_id", unit_id),
                "entity_group_id": source.get("entity_group_id", allocated.get("entity_group_id", unit_id)),
            }
            allocated = {
                **allocated,
                "unit_id": unit_id,
                "raw_content": raw_content,
                "semantic_category": _category(source),
                "privacy_risk": privacy_risk,
                "task_dependency": task_dependency,
                "action": action,
                "transformed_content": transformed,
                "visible_to_cloud": visible,
                "mention_id": allocated.get("mention_id", source.get("mention_id", unit_id)),
                "entity_group_id": allocated.get("entity_group_id", source.get("entity_group_id", unit_id)),
            }
            direct, direct_metadata = estimate_direct_visibility(
                source,
                allocated,
                cloud_request_text=minimal_cloud_request,
            )
            recoverability, recoverability_metadata = estimate_fast_recoverability(source, allocated)
            semantic_backend = self.semantic_backend if self.config.enable_semantic_embeddings else None
            semantic, semantic_metadata = estimate_semantic_preservation(
                source,
                allocated,
                semantic_backend,
                self.config,
            )
            if semantic_metadata.get("backend_error"):
                warnings.append(f"semantic_backend_failed:{unit_id}")
            prepared.append(
                {
                    "unit_id": unit_id,
                    "source": source,
                    "allocated": allocated,
                    "direct_visibility": direct,
                    "recoverability": recoverability,
                    "semantic_preservation": semantic,
                    "feature_metadata": {
                        "direct_visibility": direct_metadata,
                        "recoverability": recoverability_metadata,
                        "semantic_preservation": semantic_metadata,
                    },
                }
            )
            base_features.append(
                {
                    "unit_id": unit_id,
                    "semantic_category": _category(source),
                    "visible_to_cloud": visible,
                    "direct_visibility": direct,
                    "recoverability": recoverability,
                    "semantic_preservation": semantic,
                }
            )

        domain = str(task.get("domain") or task.get("task_type") or "medical")
        unit_features: list[UnitExposureFeatures] = []
        for record in prepared:
            source = record["source"]
            allocated = record["allocated"]
            if self.config.enable_indirect_inference:
                indirect, indirect_metadata = estimate_indirect_inference(
                    target_unit=source,
                    all_unit_base_features=base_features,
                    domain=domain,
                )
            else:
                indirect, indirect_metadata = 0.0, {"disabled": True, "contributors": []}
            learnable = combine_unit_exposure(
                action=allocated["action"],
                direct_visibility=record["direct_visibility"],
                recoverability=record["recoverability"],
                semantic_preservation=record["semantic_preservation"],
                indirect_inference=indirect,
                config=self.config,
            )
            privacy_risk = safe_float(source.get("privacy_risk"), 0.5)
            dependency = safe_float(source.get("task_dependency"), 0.5)
            sensitive = clamp(privacy_risk * learnable)
            avoidable = clamp(privacy_risk * (1.0 - dependency) * learnable)
            metadata = dict(record["feature_metadata"])
            metadata["indirect_inference"] = indirect_metadata
            source_metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
            if source_metadata.get("category_normalization"):
                metadata["category_normalization"] = dict(source_metadata["category_normalization"])
            unit_features.append(
                UnitExposureFeatures(
                    unit_id=record["unit_id"],
                    semantic_category=_category(source),
                    action=allocated["action"],
                    privacy_risk=privacy_risk,
                    task_dependency=dependency,
                    raw_content=source.get("raw_content"),
                    transformed_content=allocated.get("transformed_content"),
                    visible_to_cloud=bool(allocated.get("visible_to_cloud")),
                    direct_visibility=record["direct_visibility"],
                    recoverability=record["recoverability"],
                    semantic_preservation=record["semantic_preservation"],
                    indirect_inference=indirect,
                    learnable_exposure=learnable,
                    sensitive_exposure=sensitive,
                    avoidable_exposure=avoidable,
                    mention_id=str(allocated.get("mention_id") or record["unit_id"]),
                    entity_group_id=str(allocated.get("entity_group_id") or record["unit_id"]),
                    metadata=metadata,
                )
            )

        risk_mass = sum(unit.privacy_risk for unit in unit_features)
        denominator = max(risk_mass, self.config.epsilon)
        sensitivity_weighted = clamp(sum(unit.sensitive_exposure for unit in unit_features) / denominator)
        avoidable_exposure = clamp(sum(unit.avoidable_exposure for unit in unit_features) / denominator)
        if self.config.enable_joint_exposure:
            joint_exposure, joint_records = estimate_joint_exposure(unit_features, domain)
        else:
            joint_exposure, joint_records = 0.0, []
        if self.config.enable_metadata_exposure:
            metadata_exposure, metadata_details = estimate_metadata_exposure(
                task=task,
                cloud_observation=observation,
                minimal_cloud_request=minimal_cloud_request,
                num_total_units=len(unit_features),
                config=self.config,
            )
        else:
            metadata_exposure = 0.0
            metadata_details = {"disabled": True}
        raw_score = clamp(
            self.config.lambda_sensitive * sensitivity_weighted
            + self.config.lambda_avoidable * avoidable_exposure
            + self.config.lambda_joint * joint_exposure
            + self.config.lambda_metadata * metadata_exposure
        )
        normalizer = 1.0 - math.exp(-self.config.kappa)
        total_exposure = clamp((1.0 - math.exp(-self.config.kappa * raw_score)) / normalizer)
        backend_metadata = {
            "backend_class": type(self.semantic_backend).__name__ if self.semantic_backend is not None else None,
            "embedding_cache_size": len(getattr(self.semantic_backend, "embedding_cache", {})),
            "similarity_cache_size": len(getattr(self.semantic_backend, "similarity_cache", {})),
            "model_load_count": int(getattr(self.semantic_backend, "model_load_count", 0)),
            "encode_count": int(getattr(self.semantic_backend, "encode_count", 0)),
        }
        entity_exposures = aggregate_entity_direct_exposure(unit_features)
        entity_comparison = compare_mention_entity_exposure(unit_features)
        return ExposureResult(
            estimator="fast_tie_v1",
            estimator_type=ESTIMATOR_TYPE,
            total_exposure=total_exposure,
            raw_score=raw_score,
            sensitivity_weighted_exposure=sensitivity_weighted,
            avoidable_exposure=avoidable_exposure,
            joint_exposure=joint_exposure,
            metadata_exposure=metadata_exposure,
            unit_exposures=unit_features,
            entity_exposures=entity_exposures,
            joint_exposures=joint_records,
            metadata_exposure_details=metadata_details,
            weights={
                "alpha_visibility": self.config.alpha_visibility,
                "alpha_recoverability": self.config.alpha_recoverability,
                "alpha_semantic": self.config.alpha_semantic,
                "alpha_inference": self.config.alpha_inference,
                "lambda_sensitive": self.config.lambda_sensitive,
                "lambda_avoidable": self.config.lambda_avoidable,
                "lambda_joint": self.config.lambda_joint,
                "lambda_metadata": self.config.lambda_metadata,
                "kappa": self.config.kappa,
                "semantic_embedding_weight": self.config.semantic_embedding_weight,
                "semantic_strategy_weight": self.config.semantic_strategy_weight,
            },
            warnings=list(dict.fromkeys(warnings)),
            metadata={
                "estimator_type": ESTIMATOR_TYPE,
                "domain": domain,
                "risk_mass": risk_mass,
                "requested_exposure_aggregation_level": requested_aggregation_level,
                "exposure_aggregation_level": "mention",
                "entity_total_aggregation_implemented": False,
                "entity_direct_visibility_summary": entity_comparison,
                "entity_risk_aggregation": "max",
                "entity_dependency_aggregation": "max",
                "category_normalization_summary": category_summary,
                "semantic_backend": backend_metadata,
                "components_enabled": {
                    "semantic_embeddings": self.config.enable_semantic_embeddings,
                    "indirect_inference": self.config.enable_indirect_inference,
                    "joint_exposure": self.config.enable_joint_exposure,
                    "metadata_exposure": self.config.enable_metadata_exposure,
                },
            },
        )

    def precompute_candidate_features(
        self,
        information_units: list[dict[str, Any]],
        action_candidates: dict[str, list[Any]],
    ) -> dict[str, dict[str, dict[str, Any]]]:
        normalized_units = normalize_information_units(information_units, copy_units=True)
        source_by_id = {_unit_id(unit): dict(unit) for unit in normalized_units}
        output: dict[str, dict[str, dict[str, Any]]] = {}
        for unit_id, candidates in action_candidates.items():
            source = source_by_id.get(str(unit_id), {"id": str(unit_id)})
            output[str(unit_id)] = {}
            for candidate_value in candidates:
                candidate = _candidate_dict(candidate_value)
                action_value = candidate.get("action", "local")
                action = str(getattr(action_value, "value", action_value))
                allocated = {
                    "unit_id": str(unit_id),
                    "raw_content": source.get("raw_content"),
                    "semantic_category": _category(source),
                    "action": action,
                    "transformed_content": candidate.get("transformed_content"),
                    "visible_to_cloud": bool(candidate.get("visible_to_cloud", action != "local")),
                    "metadata": candidate.get("metadata", {}),
                }
                direct, direct_metadata = estimate_direct_visibility(source, allocated)
                recoverability, recoverability_metadata = estimate_fast_recoverability(source, allocated)
                backend = self.semantic_backend if self.config.enable_semantic_embeddings else None
                semantic, semantic_metadata = estimate_semantic_preservation(source, allocated, backend, self.config)
                output[str(unit_id)][action] = {
                    "direct_visibility": direct,
                    "recoverability": recoverability,
                    "semantic_preservation": semantic,
                    "metadata": {
                        "direct_visibility": direct_metadata,
                        "recoverability": recoverability_metadata,
                        "semantic_preservation": semantic_metadata,
                    },
                }
        return output
