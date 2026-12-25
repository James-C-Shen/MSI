"""Fast-TIE v1 lightweight task-aware exposure aggregation."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation
from te_msi.categories import (
    normalize_information_units,
    normalize_semantic_category,
    summarize_category_normalization,
)
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.aggregation import aggregate_risk_weighted_exposure
from te_msi.exposure.direct_visibility import estimate_direct_visibility, normalize_action, parse_bool
from te_msi.exposure.entity_direct import aggregate_entity_exposure, compare_mention_entity_exposure
from te_msi.exposure.entity_recoverability import aggregate_entity_recoverability
from te_msi.exposure.fast_recoverability_calibration import load_fast_recoverability_calibration
from te_msi.exposure.indirect_inference import estimate_indirect_inference
from te_msi.exposure.joint_exposure import (
    estimate_joint_exposure,
    joint_template_metadata,
)
from te_msi.exposure.metadata_exposure import estimate_metadata_exposure
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2
from te_msi.exposure.recoverability import RecoverabilityEstimate
from te_msi.exposure.recoverability_features import extract_recoverability_features_from_runtime
from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from te_msi.exposure.schemas import ExposureResult, UnitExposureFeatures
from te_msi.exposure.semantic_preservation import (
    SemanticSimilarityBackend,
    MiniLMSimilarityBackend,
    estimate_semantic_preservation,
)
from te_msi.exposure.utils import clamp, safe_float
from te_msi.parser.entity_grouping import assign_entity_groups
from te_msi.exposure.attacker_knowledge import get_attacker_knowledge_profile


VALID_ACTIONS = {"local", "abstract", "obfuscate", "disclose"}
ESTIMATOR_TYPE = "lightweight_task_aware_exposure_surrogate"


def combine_unit_exposure(
    action: str,
    direct_visibility: float,
    recoverability: float,
    semantic_preservation: float,
    indirect_inference: float,
    config: FastTIEConfig,
) -> float:
    """Combine the three primary TIE terms; inference is diagnostic-only."""
    del indirect_inference
    if action == "local":
        selected_recoverability = (
            0.0 if config.recoverability_total_component == "diagnostic_only"
            else clamp(recoverability)
        )
        return clamp(max(direct_visibility, selected_recoverability))
    weighted = (
        config.alpha_visibility * clamp(direct_visibility)
        + config.alpha_recoverability * clamp(recoverability)
        + config.alpha_semantic * clamp(semantic_preservation)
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


def _manifest_dict(record: Any) -> dict[str, Any]:
    return record.to_dict() if hasattr(record, "to_dict") else dict(record)


def _select_recoverability_component(
    estimate: RecoverabilityEstimate,
    config: FastTIEConfig,
) -> tuple[float, str, bool, str | None]:
    """Select the value that is actually fed into Fast-TIE.

    Request-aware diagnostics preserve absolute ``observation_probability``;
    the selected feature is explicitly labelled so displayed and aggregated
    values cannot diverge without a recorded fallback.
    """

    requested = config.recoverability_total_component
    if requested == "diagnostic_only":
        return 0.0, "diagnostic_only", False, None
    values = {
        "legacy_proxy": estimate.legacy_proxy,
        "observation_absolute": estimate.observation_probability,
        "residual_over_direct": estimate.residual_over_direct,
    }
    selected = values.get(requested)
    if selected is not None:
        return clamp(selected), requested, False, None
    fallback = estimate.legacy_proxy if estimate.legacy_proxy is not None else 0.0
    return clamp(fallback), f"{requested}_fallback_legacy_proxy", True, (
        f"requested component {requested!r} unavailable; used legacy_proxy"
    )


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
        self.recoverability_gbt: GBTRecoverabilityEstimator | None = None
        self.recoverability_candidate_universe: dict[str, Any] | None = None
        self.recoverability_runtime_counters = {
            "attack_model_calls": 0,
            "candidate_scorer_calls": 0,
            "cloud_api_calls": 0,
            "gbt_predict_calls": 0,
            "silent_fallback_count": 0,
        }
        if self.config.recoverability_mode == "learned_gbt_v1":
            try:
                self.recoverability_gbt = GBTRecoverabilityEstimator.load(
                    str(self.config.recoverability_gbt_artifact_path),
                    attacker_profile_id=self.config.recoverability_attacker_profile_id,
                )
                universe_path = self.config.recoverability_gbt_candidate_universe_path
                if universe_path:
                    self.recoverability_candidate_universe = json.loads(Path(universe_path).read_text(encoding="utf-8"))
                    expected_count = self.recoverability_candidate_universe.get("configured_candidate_count")
                    self.recoverability_gbt.assert_compatible(candidate_count_policy=expected_count)
            except Exception:
                if self.config.recoverability_gbt_strict or self.config.recoverability_gbt_fallback == "error":
                    raise
                # A fallback must be explicitly configured and remains visible
                # in runtime metadata; it is never silently selected.
                self.recoverability_runtime_counters["silent_fallback_count"] += 1
                raise ValueError(
                    "Recoverability GBT fallback was requested but automatic fallback is disabled; "
                    "select the fallback recoverability_mode explicitly"
                )
        if semantic_backend is not None:
            self.semantic_backend = semantic_backend
        elif self.config.enable_semantic_embeddings and self.config.embedding_model_path:
            self.semantic_backend = MiniLMSimilarityBackend(
                model_path=self.config.embedding_model_path,
                device=self.config.semantic_device,
                backend_mode=self.config.semantic_backend_mode,
                local_files_only=self.config.semantic_local_files_only,
            )
        else:
            self.semantic_backend = None
        # The estimator is reused across many search states for one request.
        # Cache only action-independent normalization/grouping and deterministic
        # semantic features; keys include the complete source context.
        self._static_context_cache: dict[str, dict[str, Any]] = {}
        self._allocated_group_cache: dict[str, list[dict[str, Any]]] = {}
        self._semantic_feature_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.static_cache_hits = 0
        self.static_cache_misses = 0
        self.semantic_cache_hits = 0
        self.semantic_cache_misses = 0
        if self.config.strict_real_semantic_backend and self.semantic_backend is None:
            raise ValueError(
                "strict_real_semantic_backend=True requires enable_semantic_embeddings "
                "and a local embedding_model_path"
            )
        if self.config.strict_real_semantic_backend:
            self.preload()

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
        """Normalize and group source units once for all search states."""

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
        context = {
            "normalized_units": normalized_units,
            "category_summary": summarize_category_normalization(normalized_units),
            "source_by_id": source_by_id,
            "ordered_ids": list(source_by_id),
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
        """Reuse action-independent entity grouping for an allocation shape."""

        signature = self._cache_key(
            {
                "domain": domain,
                "task_type": task_type,
                "units": [
                    {
                        "unit_id": unit.get("unit_id", unit.get("id", "")),
                        "mention_id": unit.get("mention_id"),
                        "raw_content": unit.get("raw_content", unit.get("text", "")),
                        "semantic_category": unit.get(
                            "semantic_category",
                            unit.get("category"),
                        ),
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
            metadata["entity_grouping"] = copy.deepcopy(
                grouping.get("entity_grouping") or {}
            )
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
        self._semantic_feature_cache[key] = (
            float(semantic),
            copy.deepcopy(metadata),
        )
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
        # Compatibility with the project's MiniLM backend, which keeps lazy
        # loading behind _ensure_loaded().
        elif hasattr(self.semantic_backend, "_ensure_loaded"):
            self.semantic_backend._ensure_loaded()
        elif hasattr(self.semantic_backend, "_load"):
            self.semantic_backend._load()
        diagnostics = (
            self.semantic_backend.diagnostics()
            if hasattr(self.semantic_backend, "diagnostics")
            else None
        )
        if self.config.strict_real_semantic_backend and (
            not diagnostics or not diagnostics.get("using_real_embeddings", False)
        ):
            raise RuntimeError(
                "Strict Fast-TIE semantic backend did not report real embeddings: "
                f"{diagnostics or type(self.semantic_backend).__name__}"
            )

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
        manifest_by_id: dict[str, dict[str, Any]] = {}
        for record in (emission_manifest or []):
            payload = _manifest_dict(record)
            for key in (payload.get("mention_id"), payload.get("unit_id")):
                if key:
                    manifest_by_id[str(key)] = payload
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
            and self.config.recoverability_use_actual_request
            and emission_manifest is None
        ):
            message = "request_aware_recoverability_missing_emission_manifest"
            if self.config.strict_request_aware_recoverability:
                raise ValueError(
                    "Formal request-aware Fast-TIE requires the final emission_manifest"
                )
            warnings.append(message)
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
            action = normalize_action(action_value)
            if action not in VALID_ACTIONS:
                warnings.append(f"unknown_action:{unit_id}")
                if self.config.recoverability_unknown_strategy_policy == "error":
                    raise ValueError(f"unknown_action:{action_value}")
                action = "unknown"
            visible = parse_bool(allocated.get("visible_to_cloud"), default=action != "local")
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
            if self.config.recoverability_mode == "learned_gbt_v1":
                if self.recoverability_gbt is None:
                    raise RuntimeError("learned_gbt_v1 estimator was not loaded")
                feature_channels = extract_recoverability_features_from_runtime(
                    task=task, source_unit=source, allocated_unit=allocated,
                    minimal_cloud_request=minimal_cloud_request,
                    emission_manifest=emission_manifest or [], all_source_units=normalized_units,
                    all_allocated_units=allocated_list,
                    candidate_universe=self.recoverability_candidate_universe,
                    attacker_profile_id=self.config.recoverability_attacker_profile_id,
                    dataset=task.get("dataset"), direct_visibility=direct,
                    direct_visibility_metadata=direct_metadata,
                )
                before = self.recoverability_gbt.gbt_predict_calls
                learned = self.recoverability_gbt.predict(
                    prior_features=feature_channels["prior_features"],
                    target_features=feature_channels["target_features"],
                    observation_features=feature_channels["observation_features"],
                    deterministic_evidence=feature_channels["deterministic_evidence"],
                )
                self.recoverability_runtime_counters["gbt_predict_calls"] += (
                    self.recoverability_gbt.gbt_predict_calls - before
                )
                prior = learned.p_prior_hat
                target = learned.p_target_hat
                observation_probability = learned.p_obs_hat
                rec_estimate = RecoverabilityEstimate(
                    version="recoverability_gbt_student_v1", legacy_proxy=None,
                    prior_probability=prior, target_channel_probability=target,
                    observation_probability=observation_probability,
                    signed_prior_delta=(target - prior) if target is not None and prior is not None else None,
                    signed_context_delta=(observation_probability - target)
                    if observation_probability is not None and target is not None else None,
                    prior_estimate_kind="learned_gbt", target_estimate_kind="learned_gbt",
                    observation_estimate_kind="learned_gbt" if observation_probability is not None else "unavailable",
                    mode="final", source="learned_gbt_v1", closed_set=True,
                    configured_max_candidates=learned.candidate_count_policy,
                    actual_request_available=feature_channels["deterministic_evidence"]["final_observation_available"],
                    target_exact_visible=feature_channels["deterministic_evidence"]["target_exact_emitted"],
                    observation_exact_visible=feature_channels["deterministic_evidence"]["raw_in_actual_request"],
                    same_entity_visible_elsewhere=feature_channels["deterministic_evidence"]["same_entity_visible_elsewhere"],
                    attacker_profile_id=learned.attacker_profile_id,
                    metadata={"learned_estimate": learned.to_dict(), "runtime_counters": dict(self.recoverability_runtime_counters)},
                )
            else:
                rec_estimate = estimate_fast_recoverability_v2(
                    source, allocated, task=task, cloud_request_text=minimal_cloud_request,
                    cloud_observation=observation,
                    emission_record=manifest_by_id.get(mention_id) or manifest_by_id.get(unit_id),
                    all_units=normalized_units, all_allocated_units=allocated_list,
                    entity_mentions=entity_allocated.get(str(allocated.get("entity_group_id") or unit_id), []),
                    direct_visibility=direct, attacker_knowledge=self.attacker_knowledge,
                    direct_visibility_metadata=direct_metadata,
                    calibration=self.recoverability_calibration, config=self.config, mode="final",
                )
            absolute_observation = rec_estimate.observation_probability
            if self.config.recoverability_mode in {"request_aware_v2", "learned_gbt_v1"}:
                if absolute_observation is None:
                    warnings.append(f"recoverability_observation_unavailable:{unit_id}")
            else:
                absolute_observation = rec_estimate.legacy_proxy
            selected_recoverability, component_used, component_fallback, fallback_reason = (
                _select_recoverability_component(rec_estimate, self.config)
            )
            if component_fallback:
                warnings.append(f"recoverability_component_fallback:{unit_id}:{component_used}")
            if self.config.recoverability_total_component == "observation_absolute":
                total_recoverability = selected_recoverability
            elif self.config.recoverability_total_component == "residual_over_direct":
                total_recoverability = selected_recoverability
            else:
                # legacy_proxy and diagnostic_only both preserve the historical
                # aggregation path, including indirect-feature contributors.
                total_recoverability = selected_recoverability
            recoverability_metadata = rec_estimate.to_dict()
            recoverability_metadata.update({
                "recoverability_component_requested": self.config.recoverability_total_component,
                "recoverability_component_used": component_used,
                "recoverability_component_fallback_used": component_fallback,
                "recoverability_component_fallback_reason": fallback_reason,
                "observation_recoverability_absolute": absolute_observation,
            })
            warnings.extend(f"recoverability:{unit_id}:{value}" for value in rec_estimate.warnings)
            semantic, semantic_metadata = self._semantic_preservation_cached(
                source,
                allocated,
            )
            if semantic_metadata.get("backend_error") or semantic_metadata.get("fallback_used"):
                warnings.append(f"semantic_backend_failed:{unit_id}")
            prepared.append(
                {
                    "unit_id": unit_id,
                    "source": source,
                    "allocated": allocated,
                    "direct_visibility": direct,
                    "recoverability": total_recoverability,
                    "observation_recoverability": absolute_observation,
                    "recoverability_component_used": component_used,
                    "recoverability_component_fallback_used": component_fallback,
                    "recoverability_component_fallback_reason": fallback_reason,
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

        raw_domain = str(task.get("domain") or task.get("task_type") or "unknown")
        domain = raw_domain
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
            local_mode = self.config.resolved_local_exposure_mode()
            local_override = bool(
                allocated["action"] == "local"
                and local_mode == "boundary_aware"
                and learnable > clamp(indirect)
            )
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
                    visible_to_cloud=parse_bool(allocated.get("visible_to_cloud"), default=False),
                    direct_visibility=record["direct_visibility"],
                    recoverability=record["recoverability"],
                    recoverability_component_used=record["recoverability_component_used"],
                    semantic_preservation=record["semantic_preservation"],
                    indirect_inference=indirect,
                    learnable_exposure=learnable,
                    sensitive_exposure=sensitive,
                    avoidable_exposure=avoidable,
                    recoverability_legacy_proxy=record["recoverability_estimate"].legacy_proxy,
                    prior_recoverability=record["recoverability_estimate"].prior_probability,
                    prior_recoverability_proxy=record["recoverability_estimate"].prior_proxy,
                    target_channel_recoverability=record["recoverability_estimate"].target_channel_probability,
                    observation_recoverability=record["recoverability_estimate"].observation_probability,
                    contextual_recovery_gain=record["recoverability_estimate"].contextual_recovery_gain,
                    normalized_contextual_gain=record["recoverability_estimate"].normalized_contextual_gain,
                    recovery_gain_over_prior=record["recoverability_estimate"].recovery_gain_over_prior,
                    signed_prior_delta=record["recoverability_estimate"].signed_prior_delta,
                    absolute_residual_over_direct=record["recoverability_estimate"].absolute_residual_over_direct,
                    normalized_residual_over_direct=record["recoverability_estimate"].normalized_residual_over_direct,
                    residual_over_direct=record["recoverability_estimate"].residual_over_direct,
                    recoverability_metadata=metadata.get("recoverability", record["recoverability_estimate"].to_dict()),
                    recoverability_fallback_used=record["recoverability_component_fallback_used"],
                    recoverability_fallback_reason=record["recoverability_component_fallback_reason"],
                    nominal_action=allocated["action"],
                    local_exposure_mode=local_mode if allocated["action"] == "local" else None,
                    local_boundary_override_applied=local_override,
                    local_direct_visibility=record["direct_visibility"] if allocated["action"] == "local" else None,
                    local_recoverability=record["recoverability"] if allocated["action"] == "local" else None,
                    local_final_learnable_exposure=learnable if allocated["action"] == "local" else None,
                    mention_id=str(allocated.get("mention_id") or record["unit_id"]),
                    entity_group_id=str(allocated.get("entity_group_id") or record["unit_id"]),
                    metadata=metadata,
                )
            )

        entity_exposures = aggregate_entity_exposure(unit_features)
        entity_recoverability = {
            record["entity_group_id"]: record
            for record in aggregate_entity_recoverability(unit_features)
        }
        for entity in entity_exposures:
            entity.update(entity_recoverability.get(entity["entity_group_id"], {}))

        mention_components = aggregate_risk_weighted_exposure(
            unit_features,
            epsilon=self.config.epsilon,
        )
        entity_components = aggregate_risk_weighted_exposure(
            entity_exposures,
            epsilon=self.config.epsilon,
            risk_key="entity_privacy_risk",
            dependency_key="entity_task_dependency",
            exposure_key="entity_learnable_exposure",
        )
        mention_risk_mass = mention_components["sensitivity_risk_mass"]
        mention_avoidable_risk_mass = mention_components["avoidable_risk_mass"]
        mention_sensitive_numerator = mention_components["sensitive_numerator"]
        mention_avoidable_numerator = mention_components["avoidable_numerator"]
        mention_sensitivity_weighted = mention_components["sensitivity_weighted_exposure"]
        mention_avoidable = mention_components["avoidable_exposure"]
        entity_risk_mass = entity_components["sensitivity_risk_mass"]
        entity_avoidable_risk_mass = entity_components["avoidable_risk_mass"]
        entity_sensitive_numerator = entity_components["sensitive_numerator"]
        entity_avoidable_numerator = entity_components["avoidable_numerator"]
        entity_sensitivity_weighted = entity_components["sensitivity_weighted_exposure"]
        entity_avoidable = entity_components["avoidable_exposure"]

        aggregation_level = requested_aggregation_level
        if aggregation_level == "entity":
            risk_mass = entity_risk_mass
            avoidable_risk_mass = entity_avoidable_risk_mass
            sensitivity_weighted = entity_sensitivity_weighted
            avoidable_exposure = entity_avoidable
        else:
            risk_mass = mention_risk_mass
            avoidable_risk_mass = mention_avoidable_risk_mass
            sensitivity_weighted = mention_sensitivity_weighted
            avoidable_exposure = mention_avoidable
        if self.config.enable_joint_exposure:
            joint_exposure, joint_records = estimate_joint_exposure(
                unit_features,
                domain,
                task_type=task.get("task_type"),
                entity_exposures=entity_exposures,
                aggregation_level=aggregation_level,
            )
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
        if self.semantic_backend is not None and hasattr(self.semantic_backend, "diagnostics"):
            backend_metadata = dict(self.semantic_backend.diagnostics())
        else:
            backend_metadata = {}
        backend_metadata.setdefault(
            "backend_class",
            type(self.semantic_backend).__name__ if self.semantic_backend is not None else None,
        )
        backend_metadata.setdefault("requested_backend_mode", self.config.semantic_backend_mode)
        backend_metadata.setdefault("active_backend", None)
        backend_metadata.setdefault("using_real_embeddings", False)
        backend_metadata.setdefault("backend_fallback_used", False)
        backend_metadata.setdefault("model_load_count", int(getattr(self.semantic_backend, "model_load_count", 0)))
        backend_metadata.setdefault("encode_count", int(getattr(self.semantic_backend, "encode_count", 0)))
        backend_metadata.setdefault("encoded_text_count", int(getattr(self.semantic_backend, "encoded_text_count", 0)))
        backend_metadata.setdefault("embedding_cache_size", len(getattr(self.semantic_backend, "embedding_cache", {})))
        backend_metadata.setdefault("similarity_cache_size", len(getattr(self.semantic_backend, "similarity_cache", {})))
        backend_metadata.setdefault("cache_hits", int(getattr(self.semantic_backend, "cache_hits", 0)))
        backend_metadata.setdefault("cache_misses", int(getattr(self.semantic_backend, "cache_misses", 0)))
        backend_metadata.setdefault("model_path", self.config.embedding_model_path)
        backend_metadata.setdefault("device", self.config.semantic_device)
        entity_comparison = compare_mention_entity_exposure(unit_features)
        joint_metadata = joint_template_metadata(raw_domain, task.get("task_type"))
        joint_metadata["activated_template_names"] = [
            record.template_name for record in joint_records if record.activated
        ]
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
                "indirect_inference_role": "diagnostic_only",
                "main_tie_components": ["direct_visibility", "recoverability", "semantic_preservation"],
                "domain": domain,
                "raw_domain": raw_domain,
                "risk_mass": risk_mass,
                "sensitivity_risk_mass": risk_mass,
                "avoidable_risk_mass": avoidable_risk_mass,
                "avoidable_numerator": (
                    entity_avoidable_numerator
                    if aggregation_level == "entity"
                    else mention_avoidable_numerator
                ),
                "aggregation_level": aggregation_level,
                "requested_exposure_aggregation_level": requested_aggregation_level,
                "exposure_aggregation_level": aggregation_level,
                "entity_total_aggregation_implemented": aggregation_level == "entity",
                "entity_direct_visibility_summary": entity_comparison,
                "mention_count": len(unit_features),
                "entity_count": len(entity_exposures),
                "duplicate_entity_count": sum(
                    int(entity.get("mention_count", 0)) > 1 for entity in entity_exposures
                ),
                "mention_total_components": mention_components,
                "entity_total_components": entity_components,
                "mention_entity_component_delta": {
                    key: mention_components[key] - entity_components[key]
                    for key in mention_components
                },
                "recoverability_mode": self.config.recoverability_mode,
                "recoverability_total_component": self.config.recoverability_total_component,
                "recoverability_component_used": (
                    sorted({unit.recoverability_component_used for unit in unit_features})[0]
                    if len({unit.recoverability_component_used for unit in unit_features}) == 1
                    and unit_features
                    else "mixed"
                ),
                "recoverability_component_by_unit": {
                    unit.unit_id: unit.recoverability_component_used for unit in unit_features
                },
                "recoverability_fallbacks": [
                    {
                        "unit_id": unit.unit_id,
                        "reason": unit.recoverability_fallback_reason,
                    }
                    for unit in unit_features if unit.recoverability_fallback_used
                ],
                "recoverability_version": self.config.recoverability_version,
                "local_exposure_mode": self.config.resolved_local_exposure_mode(),
                "request_aware_data_available": all(
                    bool(unit.recoverability_metadata.get("request_aware_data_available"))
                    for unit in unit_features
                ) if unit_features else False,
                "request_boundary_source": observation.get("metadata", {}).get("request_boundary_source"),
                "attacker_profile_id": self.attacker_knowledge.profile_id,
                "recoverability_calibration_version": (
                    self.recoverability_calibration or {}
                ).get("version"),
                "entity_risk_aggregation": "max",
                "entity_dependency_aggregation": "max",
                "category_normalization_summary": category_summary,
                "joint_templates": joint_metadata,
                "semantic_backend": backend_metadata,
                "recoverability_runtime_counters": dict(self.recoverability_runtime_counters),
                "components_enabled": {
                    "semantic_embeddings": self.config.enable_semantic_embeddings,
                    "indirect_inference_diagnostic": self.config.enable_indirect_inference,
                    "indirect_inference_in_main_tie": False,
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
                action = normalize_action(action_value)
                if action not in VALID_ACTIONS:
                    if self.config.recoverability_unknown_strategy_policy == "error":
                        raise ValueError(f"unknown_action:{action_value}")
                    action = "unknown"
                allocated = {
                    "unit_id": str(unit_id),
                    "raw_content": source.get("raw_content"),
                    "semantic_category": _category(source),
                    "action": action,
                    "transformed_content": candidate.get("transformed_content"),
                    "visible_to_cloud": parse_bool(candidate.get("visible_to_cloud"), default=action != "local"),
                    "metadata": candidate.get("metadata", {}),
                    "mention_id": source.get("mention_id", str(unit_id)),
                    "entity_group_id": source.get("entity_group_id", str(unit_id)),
                }
                direct, direct_metadata = estimate_direct_visibility(source, allocated)
                component_used = "candidate_precompute_proxy"
                component_fallback = False
                fallback_reason = None
                if self.config.recoverability_mode == "learned_gbt_v1":
                    if self.recoverability_gbt is None:
                        raise RuntimeError("learned_gbt_v1 estimator was not loaded")
                    channels = extract_recoverability_features_from_runtime(
                        task={}, source_unit=source, allocated_unit=allocated,
                        minimal_cloud_request=None, emission_manifest=[],
                        all_source_units=normalized_units, all_allocated_units=[allocated],
                        candidate_universe=self.recoverability_candidate_universe,
                        attacker_profile_id=self.config.recoverability_attacker_profile_id,
                        direct_visibility=direct, direct_visibility_metadata=direct_metadata,
                    )
                    before = self.recoverability_gbt.gbt_predict_calls
                    learned = self.recoverability_gbt.predict(
                        prior_features=channels["prior_features"],
                        target_features=channels["target_features"],
                        observation_features=channels["observation_features"],
                        deterministic_evidence=channels["deterministic_evidence"],
                    )
                    self.recoverability_runtime_counters["gbt_predict_calls"] += (
                        self.recoverability_gbt.gbt_predict_calls - before
                    )
                    rec_estimate = RecoverabilityEstimate(
                        version="recoverability_gbt_student_v1",
                        prior_probability=learned.p_prior_hat,
                        target_channel_probability=learned.p_target_hat,
                        observation_probability=None,
                        prior_estimate_kind="learned_gbt", target_estimate_kind="learned_gbt",
                        observation_estimate_kind="unavailable", mode="candidate_precompute",
                        source="learned_gbt_v1", closed_set=True, actual_request_available=False,
                        attacker_profile_id=learned.attacker_profile_id,
                        metadata={"learned_estimate": learned.to_dict()},
                    )
                    recoverability = learned.p_target_hat or 0.0
                    component_used = "target_channel_candidate_proxy"
                    component_fallback = True
                else:
                    rec_estimate = estimate_fast_recoverability_v2(
                        source, allocated, attacker_knowledge=self.attacker_knowledge,
                        calibration=self.recoverability_calibration, config=self.config,
                        mode="candidate_precompute",
                    )
                    recoverability, component_used, component_fallback, fallback_reason = (
                        _select_recoverability_component(rec_estimate, self.config)
                    )
                recoverability_metadata = rec_estimate.to_dict()
                recoverability_metadata.update({
                    "recoverability_component_requested": self.config.recoverability_total_component,
                    "recoverability_component_used": component_used,
                    "recoverability_component_fallback_used": component_fallback,
                    "recoverability_component_fallback_reason": fallback_reason,
                })
                backend = self.semantic_backend if self.config.enable_semantic_embeddings else None
                semantic, semantic_metadata = estimate_semantic_preservation(source, allocated, backend, self.config)
                output[str(unit_id)][action] = {
                    "direct_visibility": direct,
                    "recoverability": recoverability,
                    "recoverability_legacy_proxy": rec_estimate.legacy_proxy,
                    "prior_recoverability": rec_estimate.prior_probability,
                    "prior_recoverability_proxy": rec_estimate.prior_proxy,
                    "target_channel_recoverability": rec_estimate.target_channel_probability,
                    "observation_recoverability": rec_estimate.observation_probability,
                    "recoverability_component_used": component_used,
                    "semantic_preservation": semantic,
                    "metadata": {
                        "direct_visibility": direct_metadata,
                        "recoverability": recoverability_metadata,
                        "semantic_preservation": semantic_metadata,
                    },
                }
        return output
