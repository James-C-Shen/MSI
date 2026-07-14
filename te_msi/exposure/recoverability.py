"""Legacy and request-aware Recoverability estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from te_msi.exposure.direct_visibility import normalize_action, parse_bool
from te_msi.exposure.recoverability_registry import (
    RECOVERABILITY_STRATEGY_REGISTRY,
    STRATEGY_ALIASES,
    resolve_recoverability_strategy,
)
from te_msi.exposure.utils import clamp, normalize_text, transform_metadata


# Public compatibility mapping retained for callers that imported the old name.
RECOVERABILITY_PRIORS = {
    **{key: value.legacy_prior for key, value in RECOVERABILITY_STRATEGY_REGISTRY.items()},
    **{
        alias: RECOVERABILITY_STRATEGY_REGISTRY[canonical].legacy_prior
        for alias, canonical in STRATEGY_ALIASES.items()
    },
}


@dataclass
class RecoverabilityEstimate:
    version: str = "recoverability_v2"
    legacy_proxy: float | None = None
    prior_probability: float | None = None
    target_channel_probability: float | None = None
    observation_probability: float | None = None
    signed_context_delta: float | None = None
    contextual_recovery_gain: float | None = None
    normalized_contextual_gain: float | None = None
    recovery_gain_over_prior: float | None = None
    normalized_recovery_gain_over_prior: float | None = None
    residual_over_direct: float | None = None
    mode: str = "final"
    source: str = "unavailable"
    calibrated: bool = False
    closed_set: bool = False
    actual_request_available: bool = False
    emission_manifest_available: bool = False
    request_boundary_checked: bool = False
    attacker_profile_id: str | None = None
    calibration_version: str | None = None
    support_count: int | None = None
    confidence: float | None = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        probability_fields = (
            "legacy_proxy", "prior_probability", "target_channel_probability",
            "observation_probability", "contextual_recovery_gain",
            "normalized_contextual_gain", "normalized_recovery_gain_over_prior",
            "residual_over_direct", "confidence",
        )
        for name in probability_fields:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, clamp(float(value)))
        for name in ("signed_context_delta", "recovery_gain_over_prior"):
            value = getattr(self, name)
            if value is not None:
                value = float(value)
                setattr(self, name, max(-1.0, min(1.0, value)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _legacy_estimate(unit: dict[str, Any], allocated_unit: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    action = normalize_action(allocated_unit.get("action", "local"))
    visible = parse_bool(allocated_unit.get("visible_to_cloud"), default=action != "local")
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    transformed = normalize_text(allocated_unit.get("transformed_content"))
    transform = transform_metadata(allocated_unit)
    strategy = str(transform.get("strategy", "") or "").strip().lower()
    if action == "local" or not visible:
        score, reason = 0.0, "local_only"
    elif action == "retain":
        score, reason = 1.0, "retain_raw_content"
    elif parse_bool(transform.get("preserves_exact_value"), default=False):
        score, reason = 1.0, "transform_preserves_exact_value"
    elif raw and raw == transformed:
        score, reason = 1.0, "transformed_content_matches_raw"
    elif raw and raw in transformed:
        score, reason = 0.90, "transformed_content_contains_raw"
    else:
        default = 0.15 if action == "abstract" else 0.35 if action == "obfuscate" else 0.0
        score, reason = RECOVERABILITY_PRIORS.get(strategy, default), "strategy_prior"
    return clamp(score), {"reason": reason, "strategy": strategy, "source": "rule_or_strategy_prior"}


def estimate_fast_recoverability(
    unit: dict[str, Any], allocated_unit: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Backward-compatible legacy v1 scalar estimator."""
    return _legacy_estimate(unit, allocated_unit)


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _calibration_lookup(
    calibration: dict[str, Any] | None,
    probability_name: str,
    *,
    category: str,
    strategy: str,
    action: str,
    emission_status: str,
) -> tuple[float | None, int | None, str | None, int | None]:
    if not calibration:
        return None, None, None, None
    buckets = calibration.get("buckets") or calibration.get("lookup") or {}
    keys = [
        f"{category}|{strategy}|{action}|{emission_status}",
        f"{category}|{strategy}|{action}", f"{category}|{action}", action, "global",
    ]
    min_support = int(calibration.get("min_support", 1))
    aliases = {
        "prior_probability": "mean_calibrated_prior_probability",
        "target_channel_probability": "mean_calibrated_target_probability",
        "observation_probability": "mean_calibrated_observation_probability",
    }
    for level, key in enumerate(keys):
        entry = buckets.get(key)
        if not isinstance(entry, dict):
            continue
        support = int(entry.get("support", 0))
        if support < min_support:
            continue
        value = entry.get(probability_name, entry.get(aliases[probability_name]))
        if value is not None:
            return clamp(float(value)), support, key, level
    return None, None, None, None


def _candidate_pool_size(attacker_knowledge: Any) -> int | None:
    value = _get(attacker_knowledge, "candidate_pool_size")
    if value is None:
        value = _get(attacker_knowledge, "max_candidates")
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return size if size > 0 else None


def _same_entity_explanation(
    unit: dict[str, Any], allocated_unit: dict[str, Any], entity_mentions: list[dict[str, Any]] | None,
    request_text: str,
) -> tuple[list[str], list[str]]:
    current_id = str(allocated_unit.get("mention_id") or allocated_unit.get("unit_id") or unit.get("id") or "")
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    ids: list[str] = []
    actions: list[str] = []
    for mention in entity_mentions or []:
        mention_id = str(mention.get("mention_id") or mention.get("unit_id") or mention.get("id") or "")
        if mention_id == current_id:
            continue
        mention_raw = normalize_text(mention.get("raw_content"))
        action = normalize_action(mention.get("action", "local"))
        visible = parse_bool(mention.get("visible_to_cloud"), default=action != "local")
        if raw and mention_raw == raw and visible and raw in normalize_text(request_text):
            ids.append(mention_id)
            actions.append(action)
    return ids, actions


def estimate_fast_recoverability_v2(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
    *,
    task: dict[str, Any] | None = None,
    cloud_request_text: str | None = None,
    cloud_observation: dict[str, Any] | None = None,
    emission_record: dict[str, Any] | None = None,
    all_units: list[dict[str, Any]] | None = None,
    all_allocated_units: list[dict[str, Any]] | None = None,
    entity_mentions: list[dict[str, Any]] | None = None,
    direct_visibility: float | None = None,
    attacker_knowledge: Any | None = None,
    calibration: dict[str, Any] | None = None,
    config: Any | None = None,
    mode: str = "final",
) -> RecoverabilityEstimate:
    """Estimate prior, target-channel, and actual-observation recoverability."""
    del cloud_observation, all_units, all_allocated_units  # reserved, explicit API surface
    legacy, legacy_metadata = _legacy_estimate(unit, allocated_unit)
    warnings: list[str] = []
    action = normalize_action(allocated_unit.get("action", "local"))
    if action not in {"local", "abstract", "obfuscate", "retain"}:
        raw_action = str(allocated_unit.get("action"))
        if _get(config, "recoverability_unknown_strategy_policy", "warn") == "error":
            raise ValueError(f"unknown_action:{raw_action}")
        action = "unknown"
        warnings.append(f"unknown_action:{raw_action}")
    transform = transform_metadata(allocated_unit)
    strategy_value = transform.get("strategy", "")
    strategy_entry, strategy, aliased = resolve_recoverability_strategy(strategy_value)
    unknown_policy = str(_get(config, "recoverability_unknown_strategy_policy", "warn"))
    if strategy_entry is None:
        message = f"unknown_recoverability_strategy:{strategy_value or '<empty>'}"
        if unknown_policy == "error":
            raise ValueError(message)
        warnings.append(message)
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    transformed = normalize_text(allocated_unit.get("transformed_content"))
    request = normalize_text(cloud_request_text) if cloud_request_text is not None else ""
    actual_request_available = cloud_request_text is not None and mode == "final"
    request_boundary_checked = actual_request_available
    emission_status = str((emission_record or {}).get("emission_status") or "unavailable")
    emitted_statuses = {"emitted", "merged_with_equivalent_unit", "emitted_via_visible_parent"}
    exact_emitted = emission_status in emitted_statuses and bool(raw) and raw in request
    preserves_exact = parse_bool(transform.get("preserves_exact_value"), default=False)
    category = str(unit.get("semantic_category", allocated_unit.get("semantic_category", "unknown")) or "unknown")
    candidate_count = _candidate_pool_size(attacker_knowledge)
    profile_id = _get(attacker_knowledge, "profile_id", _get(config, "recoverability_attacker_profile_id"))

    prior, support, selected_key, backoff = _calibration_lookup(
        calibration, "prior_probability", category=category, strategy=strategy,
        action=action, emission_status=emission_status,
    )
    prior_source = "fast_calibration_artifact" if prior is not None else None
    calibrated = prior is not None
    if prior is None and candidate_count:
        prior = 1.0 / candidate_count
        prior_source = "closed_set_uniform_baseline"
    if prior is None and strategy_entry is not None:
        prior = strategy_entry.legacy_prior
        prior_source = "uncalibrated_legacy_strategy_fallback"

    target, target_support, target_key, target_backoff = _calibration_lookup(
        calibration, "target_channel_probability", category=category, strategy=strategy,
        action=action, emission_status=emission_status,
    )
    target_source = "fast_calibration_artifact" if target is not None else None
    if target is not None:
        calibrated = True
        support = target_support if target_support is not None else support
    elif exact_emitted or (preserves_exact and transformed and raw == transformed and raw in request):
        target, target_source = 1.0, "exact_value_observed_in_target_channel"
    elif strategy_entry is not None:
        # An exact-capable strategy is not deterministic unless its value crossed
        # the real request boundary.
        target = strategy_entry.legacy_prior
        if target >= 1.0:
            target = 0.95
        if action == "local" and target <= 0.0:
            target = max(prior or 0.0, 0.05)
        target_source = "uncalibrated_strategy_proxy"
    elif unknown_policy == "legacy_fallback":
        target, target_source = min(legacy, 0.95), "explicit_legacy_fallback"

    observation: float | None = None
    source = "observation_unavailable_without_actual_request"
    explaining_ids: list[str] = []
    explaining_actions: list[str] = []
    if mode == "candidate_precompute":
        actual_request_available = False
        request_boundary_checked = False
        source = "candidate_precompute_target_channel_only"
    elif actual_request_available:
        explaining_ids, explaining_actions = _same_entity_explanation(unit, allocated_unit, entity_mentions, request)
        if raw and raw in request:
            observation = 1.0
            source = "same_entity_visible_elsewhere" if explaining_ids else "raw_value_found_in_actual_request"
        else:
            observation, obs_support, obs_key, obs_backoff = _calibration_lookup(
                calibration, "observation_probability", category=category, strategy=strategy,
                action=action, emission_status=emission_status,
            )
            if observation is not None:
                calibrated = True
                support = obs_support if obs_support is not None else support
                selected_key, backoff = obs_key, obs_backoff
                source = "fast_calibration_full_observation"
            elif target is not None:
                observation = target
                source = "local_hidden_request_aware_proxy" if action == "local" else "uncalibrated_observation_proxy"
            if action == "retain" and emission_status not in emitted_statuses:
                warnings.append("retain_not_observed_in_request")
            if preserves_exact and emission_status not in emitted_statuses:
                warnings.append("exact_preserving_not_observed_in_request")

    signed_delta = observation - target if observation is not None and target is not None else None
    context_gain = max(0.0, signed_delta) if signed_delta is not None else None
    normalized_context = (
        context_gain / max(1.0 - target, 1e-12)
        if context_gain is not None and target is not None and target < 1.0 else 0.0 if context_gain == 0 else None
    )
    gain_prior = observation - prior if observation is not None and prior is not None else None
    normalized_prior = (
        max(0.0, gain_prior) / max(1.0 - prior, 1e-12)
        if gain_prior is not None and prior is not None and prior < 1.0 else 0.0 if gain_prior == 0 else None
    )
    residual = max(0.0, observation - clamp(direct_visibility or 0.0)) if observation is not None else None
    calibration_version = str(calibration.get("version")) if calibration else None
    confidence = None
    if support is not None:
        confidence = support / (support + 10.0)
    metadata = {
        "recoverability_mode": "request_aware_v2",
        "estimation_mode": mode,
        "legacy_metadata": legacy_metadata,
        "strategy": strategy,
        "raw_strategy": str(strategy_value or ""),
        "strategy_registered": strategy_entry is not None,
        "strategy_aliased": aliased,
        "strategy_metadata": strategy_entry.to_dict() if strategy_entry else None,
        "prior_source": prior_source,
        "target_channel_source": target_source,
        "candidate_pool_size": candidate_count,
        "emission_status": emission_status,
        "observation_recoverability_available": observation is not None,
        "selected_calibration_key": selected_key or target_key,
        "calibration_backoff_level": backoff if selected_key else target_backoff,
        "explaining_mention_ids": explaining_ids,
        "explaining_actions": explaining_actions,
        "entity_group_id": allocated_unit.get("entity_group_id", unit.get("entity_group_id")),
        "task_domain": (task or {}).get("domain"),
        "uncalibrated_proxy": not calibrated,
        "closed_set_probability_semantics": bool(candidate_count),
    }
    return RecoverabilityEstimate(
        legacy_proxy=legacy, prior_probability=prior,
        target_channel_probability=target, observation_probability=observation,
        signed_context_delta=signed_delta, contextual_recovery_gain=context_gain,
        normalized_contextual_gain=normalized_context,
        recovery_gain_over_prior=gain_prior,
        normalized_recovery_gain_over_prior=normalized_prior,
        residual_over_direct=residual, mode=mode, source=source,
        calibrated=calibrated, closed_set=bool(candidate_count),
        actual_request_available=actual_request_available,
        emission_manifest_available=emission_record is not None,
        request_boundary_checked=request_boundary_checked,
        attacker_profile_id=profile_id, calibration_version=calibration_version,
        support_count=support, confidence=confidence,
        warnings=list(dict.fromkeys(warnings)), metadata=metadata,
    )
