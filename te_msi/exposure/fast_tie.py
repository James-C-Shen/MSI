"""Fast-TIE v1 lightweight task-aware exposure aggregation."""

from __future__ import annotations

import copy
import json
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
from te_msi.exposure.entity_recoverability import aggregate_entity_recoverability
from te_msi.exposure.fast_recoverability_calibration import load_fast_recoverability_calibration
from te_msi.exposure.indirect_inference import estimate_indirect_inference
from te_msi.exposure.joint_exposure import estimate_joint_exposure
from te_msi.exposure.metadata_exposure import estimate_metadata_exposure
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2
from te_msi.exposure.schemas import ExposureResult, UnitExposureFeatures
from te_msi.exposure.semantic_preservation import (
    SemanticSimilarityBackend,
    SentenceTransformerSimilarityBackend,
    estimate_semantic_preservation,
)
from te_msi.exposure.utils import clamp, safe_float
from te_msi.parser.entity_grouping import assign_entity_groups
from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile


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
        self.recoverability_calibration = load_fast_recoverability_calibration(
            self.config.recoverability_calibration_path
        )
        self.attacker_knowledge = get_attacker_knowledge_profile(
            self.config.recoverability_attacker_profile_id
        )
        if semantic_backend is not None:
            self.semantic_backend = semantic_backend
        elif self.config.enable_semantic_embeddings and self.config.embedding_model_path:
            self.semantic_backend = SentenceTransformerSimilarityBackend(self.config.embedding_model_path, device="cpu")
        else:
            self.semantic_backend = None
        # These caches are deliberately scoped to one estimator instance. The
        # estimator is reused across search states and benchmark rows, while
        # the cache keys include the task/unit content so that no state from a
        # different sample can leak into another estimate.
        self._static_context_cache: dict[str, dict[str, Any]] = {}
        self._allocated_group_cache: dict[str, list[dict[str, Any]]] = {}
        self._semantic_feature_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.static_cache_hits = 0
        self.static_cache_misses = 0
        self.semantic_cache_hits = 0
        self.semantic_cache_misses = 0

    @staticmethod
    def _cache_key(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    def _static_context(
        self,
        task: dict[str, Any],
        information_units: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Normalize and group source units once for all states of a row."""

        key = self._cache_key(
            {
                "domain": task.get("domain"),
                "task_type": task.get("task_type"),
                "information_units": information_units,
            }
        )
        cached = self._static_context_cache.get(key)
        if cached is not None:
            self.static_cache_hits += 1
            return cached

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
        source_by_id = {_unit_id(unit): dict(unit) for unit in normalized_units}
        ordered_ids = list(source_by_id)
        context = {
            "normalized_units": normalized_units,
            "category_summary": summarize_category_normalization(normalized_units),
            "source_by_id": source_by_id,
            "ordered_ids": ordered_ids,
        }
        self._static_context_cache[key] = context
        self.static_cache_misses += 1
        return context

    def _cached_allocated_entity_groups(
        self,
        allocated_list: list[dict[str, Any]],
        *,
        domain: str | None,
        task_type: str | None,
    ) -> list[dict[str, Any]]:
        """Reuse action-independent entity grouping for each allocation shape."""

        signature = self._cache_key(
            {
                "domain": domain,
                "task_type": task_type,
                "units": [
                    {
                        "unit_id": unit.get("unit_id", unit.get("id", "")),
                        "mention_id": unit.get("mention_id"),
                        "raw_content": unit.get("raw_content", unit.get("text", "")),
                        "semantic_category": unit.get("semantic_category", unit.get("category")),
                    }
                    for unit in allocated_list
                ],
            }
        )
        cached = self._allocated_group_cache.get(signature)
        if cached is None:
            grouped = copy.deepcopy(allocated_list)
            assign_entity_groups(grouped, domain=domain, task_type=task_type)
            cached = [
                {
                    "mention_id": unit.get("mention_id"),
                    "entity_group_id": unit.get("entity_group_id"),
                    "entity_grouping": copy.deepcopy(
                        (unit.get("metadata") or {}).get("entity_grouping", {})
                    ),
                }
                for unit in grouped
            ]
            self._allocated_group_cache[signature] = cached
        for unit, grouping in zip(allocated_list, cached):
            unit["mention_id"] = grouping.get("mention_id")
            unit["entity_group_id"] = grouping.get("entity_group_id")
            metadata = unit.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
                unit["metadata"] = metadata
            metadata["entity_grouping"] = copy.deepcopy(grouping.get("entity_grouping") or {})
        return allocated_list

    def _semantic_preservation_cached(
        self,
        source: dict[str, Any],
        allocated: dict[str, Any],
    ) -> tuple[float, dict[str, Any]]:
        key = self._cache_key(
            {
                "source": {
                    "raw_content": source.get("raw_content"),
                    "semantic_category": source.get("semantic_category"),
                    "metadata": source.get("metadata", {}).get("category_normalization")
                    if isinstance(source.get("metadata"), dict)
                    else None,
                },
                "allocated": {
                    "action": allocated.get("action"),
                    "transformed_content": allocated.get("transformed_content"),
                    "visible_to_cloud": allocated.get("visible_to_cloud"),
                    "semantic_category": allocated.get("semantic_category"),
                },
                "semantic_enabled": self.config.enable_semantic_embeddings,
                "semantic_weights": {
                    "embedding": self.config.semantic_embedding_weight,
                    "strategy": self.config.semantic_strategy_weight,
                },
            }
        )
        cached = self._semantic_feature_cache.get(key)
        if cached is not None:
            self.semantic_cache_hits += 1
            return cached[0], copy.deepcopy(cached[1])
        backend = self.semantic_backend if self.config.enable_semantic_embeddings else None
        semantic, metadata = estimate_semantic_preservation(
            source,
            allocated,
            backend,
            self.config,
        )
        self._semantic_feature_cache[key] = (float(semantic), copy.deepcopy(metadata))
        self.semantic_cache_misses += 1
        return semantic, metadata

    def diagnostics(self) -> dict[str, Any]:
        return {
            "static_context_cache_entries": len(self._static_context_cache),
            "static_context_cache_hits": self.static_cache_hits,
            "static_context_cache_misses": self.static_cache_misses,
            "allocated_group_cache_entries": len(self._allocated_group_cache),
            "semantic_feature_cache_entries": len(self._semantic_feature_cache),
            "semantic_feature_cache_hits": self.semantic_cache_hits,
            "semantic_feature_cache_misses": self.semantic_cache_misses,
        }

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
        emission_manifest: list[dict[str, Any]] | None = None,
    ) -> ExposureResult:
        allocation = _allocation_dict(allocation_policy)
        requested_aggregation_level = self.config.exposure_aggregation_level
        observation = _observation_dict(cloud_observation)
        static_context = self._static_context(task, information_units)
        normalized_units = static_context["normalized_units"]
        category_summary = static_context["category_summary"]
        source_by_id = static_context["source_by_id"]
        allocated_list = allocation.get("allocated_units", [])
        self._cached_allocated_entity_groups(
            allocated_list,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
        )
        allocated_by_id = {str(unit.get("unit_id", unit.get("id", ""))): dict(unit) for unit in allocated_list}
        manifest_by_id = {
            str(record.get("mention_id") or record.get("unit_id") or ""): record
            for record in (emission_manifest or [])
        }
        entity_allocated: dict[str, list[dict[str, Any]]] = {}
        for allocated_unit in allocated_list:
            entity_allocated.setdefault(
                str(allocated_unit.get("entity_group_id") or allocated_unit.get("unit_id") or ""), []
            ).append(allocated_unit)
        ordered_ids = list(source_by_id)
        ordered_ids.extend(unit_id for unit_id in allocated_by_id if unit_id not in source_by_id)
        warnings: list[str] = []
        if (
            self.config.recoverability_mode == "request_aware_v2"
            and self.config.recoverability_total_component == "observation_absolute"
            and self.config.alpha_inference > 0
        ):
            warnings.append("possible_recoverability_inference_double_count")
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
            mention_id = str(allocated.get("mention_id") or unit_id)
            rec_estimate = estimate_fast_recoverability_v2(
                source, allocated, task=task, cloud_request_text=minimal_cloud_request,
                cloud_observation=observation,
                emission_record=manifest_by_id.get(mention_id) or manifest_by_id.get(unit_id),
                all_units=normalized_units, all_allocated_units=allocated_list,
                entity_mentions=entity_allocated.get(str(allocated.get("entity_group_id") or unit_id), []),
                direct_visibility=direct, attacker_knowledge=self.attacker_knowledge,
                calibration=self.recoverability_calibration, config=self.config, mode="final",
            )
            if self.config.recoverability_mode == "request_aware_v2":
                recoverability = rec_estimate.observation_probability
                if recoverability is None:
                    recoverability = rec_estimate.legacy_proxy or 0.0
                    warnings.append(f"recoverability_observation_unavailable:{unit_id}")
            else:
                recoverability = rec_estimate.legacy_proxy or 0.0
            if self.config.recoverability_total_component == "observation_absolute":
                total_recoverability = rec_estimate.observation_probability or 0.0
            elif self.config.recoverability_total_component == "residual_over_direct":
                total_recoverability = rec_estimate.residual_over_direct or 0.0
            else:
                # legacy_proxy and diagnostic_only both preserve the historical
                # aggregation path, including indirect-feature contributors.
                total_recoverability = rec_estimate.legacy_proxy or 0.0
            recoverability_metadata = rec_estimate.to_dict()
            warnings.extend(f"recoverability:{unit_id}:{value}" for value in rec_estimate.warnings)
            semantic, semantic_metadata = self._semantic_preservation_cached(
                source,
                allocated,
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
                    "recoverability_estimate": rec_estimate,
                    "total_recoverability": total_recoverability,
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
                    "recoverability": total_recoverability,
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
                recoverability=record["total_recoverability"],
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
                    recoverability_legacy_proxy=record["recoverability_estimate"].legacy_proxy,
                    prior_recoverability=record["recoverability_estimate"].prior_probability,
                    target_channel_recoverability=record["recoverability_estimate"].target_channel_probability,
                    observation_recoverability=record["recoverability_estimate"].observation_probability,
                    contextual_recovery_gain=record["recoverability_estimate"].contextual_recovery_gain,
                    normalized_contextual_gain=record["recoverability_estimate"].normalized_contextual_gain,
                    recovery_gain_over_prior=record["recoverability_estimate"].recovery_gain_over_prior,
                    residual_over_direct=record["recoverability_estimate"].residual_over_direct,
                    recoverability_metadata=record["recoverability_estimate"].to_dict(),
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
        entity_recoverability = {
            record["entity_group_id"]: record for record in aggregate_entity_recoverability(unit_features)
        }
        for entity in entity_exposures:
            entity.update(entity_recoverability.get(entity["entity_group_id"], {}))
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
                "recoverability_mode": self.config.recoverability_mode,
                "recoverability_total_component": self.config.recoverability_total_component,
                "recoverability_version": self.config.recoverability_version,
                "attacker_profile_id": self.attacker_knowledge.profile_id,
                "recoverability_calibration_version": (
                    self.recoverability_calibration or {}
                ).get("version"),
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
                rec_estimate = estimate_fast_recoverability_v2(
                    source, allocated, attacker_knowledge=self.attacker_knowledge,
                    calibration=self.recoverability_calibration, config=self.config,
                    mode="candidate_precompute",
                )
                recoverability = rec_estimate.legacy_proxy or 0.0
                recoverability_metadata = rec_estimate.to_dict()
                semantic, semantic_metadata = self._semantic_preservation_cached(source, allocated)
                output[str(unit_id)][action] = {
                    "direct_visibility": direct,
                    "recoverability": recoverability,
                    "recoverability_legacy_proxy": rec_estimate.legacy_proxy,
                    "prior_recoverability": rec_estimate.prior_probability,
                    "target_channel_recoverability": rec_estimate.target_channel_probability,
                    "observation_recoverability": rec_estimate.observation_probability,
                    "semantic_preservation": semantic,
                    "metadata": {
                        "direct_visibility": direct_metadata,
                        "recoverability": recoverability_metadata,
                        "semantic_preservation": semantic_metadata,
                    },
                }
        return output
