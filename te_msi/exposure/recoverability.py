"""Legacy and request-aware Recoverability estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from te_msi.exposure.direct_visibility import _contains_complete_value, normalize_action, parse_bool
from te_msi.exposure.recoverability_registry import (
    RECOVERABILITY_STRATEGY_REGISTRY,
    STRATEGY_ALIASES,
    resolve_recoverability_strategy,
)
from te_msi.exposure.request_boundary_evidence import (
    RequestBoundaryEvidence,
    evidence_from_direct_visibility,
)
from te_msi.exposure.utils import clamp, normalize_text, transform_metadata


RECOVERABILITY_PRIORS = {
    **{key: value.legacy_prior for key, value in RECOVERABILITY_STRATEGY_REGISTRY.items()},
    **{alias: RECOVERABILITY_STRATEGY_REGISTRY[canonical].legacy_prior for alias, canonical in STRATEGY_ALIASES.items()},
}

ESTIMATE_KINDS = {
    "deterministic", "calibrated_closed_set", "uncalibrated_closed_set",
    "hierarchical_calibrated_proxy", "strategy_proxy", "copied_target_proxy",
    "uniform_max_candidate_proxy", "learned_gbt", "unavailable",
}


@dataclass
class RecoverabilityEstimate:
    version: str = "recoverability_v2_consistency"
    legacy_proxy: float | None = None
    prior_probability: float | None = None
    prior_proxy: float | None = None
    configured_uniform_prior_proxy: float | None = None
    target_channel_probability: float | None = None
    observation_probability: float | None = None
    signed_context_delta: float | None = None
    contextual_recovery_gain: float | None = None
    normalized_contextual_gain: float | None = None
    signed_prior_delta: float | None = None
    recovery_gain_over_prior: float | None = None
    normalized_recovery_gain_over_prior: float | None = None
    absolute_residual_over_direct: float | None = None
    normalized_residual_over_direct: float | None = None
    residual_over_direct: float | None = None
    prior_estimate_kind: str = "unavailable"
    target_estimate_kind: str = "unavailable"
    observation_estimate_kind: str = "unavailable"
    mode: str = "final"
    source: str = "unavailable"
    calibrated: bool = False
    prior_calibrated: bool = False
    target_channel_calibrated: bool = False
    observation_calibrated: bool = False
    closed_set: bool = False
    configured_max_candidates: int | None = None
    actual_candidate_count: int | None = None
    actual_request_available: bool = False
    emission_manifest_available: bool = False
    request_boundary_checked: bool = False
    target_exact_visible: bool = False
    observation_exact_visible: bool = False
    same_entity_visible_elsewhere: bool = False
    visible_parent_exposure: bool = False
    full_observation_context_modeled: bool = False
    attacker_profile_id: str | None = None
    calibration_version: str | None = None
    prior_calibration_key: str | None = None
    target_calibration_key: str | None = None
    observation_calibration_key: str | None = None
    prior_support_count: int | None = None
    target_support_count: int | None = None
    observation_support_count: int | None = None
    prior_backoff_level: int | None = None
    target_backoff_level: int | None = None
    observation_backoff_level: int | None = None
    support_count: int | None = None
    confidence: float | None = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        probability_fields = (
            "legacy_proxy", "prior_probability", "prior_proxy", "configured_uniform_prior_proxy",
            "target_channel_probability", "observation_probability", "contextual_recovery_gain",
            "normalized_contextual_gain", "recovery_gain_over_prior",
            "normalized_recovery_gain_over_prior", "absolute_residual_over_direct",
            "normalized_residual_over_direct", "residual_over_direct", "confidence",
        )
        for name in probability_fields:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, clamp(float(value)))
        for name in ("signed_context_delta", "signed_prior_delta"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, max(-1.0, min(1.0, float(value))))
        for name in ("prior_estimate_kind", "target_estimate_kind", "observation_estimate_kind"):
            if getattr(self, name) not in ESTIMATE_KINDS:
                raise ValueError(f"invalid {name}: {getattr(self, name)}")
        self.calibrated = self.observation_calibrated
        self.support_count = self.observation_support_count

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
    elif action == "disclose":
        score, reason = 1.0, "disclose_raw_content"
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


def estimate_fast_recoverability(unit: dict[str, Any], allocated_unit: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    return _legacy_estimate(unit, allocated_unit)


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _calibration_lookup(
    calibration: dict[str, Any] | None, probability_name: str, *,
    category: str, strategy: str, action: str, emission_status: str,
) -> tuple[float | None, int | None, str | None, int | None]:
    if not calibration:
        return None, None, None, None
    buckets = calibration.get("buckets") or calibration.get("lookup") or {}
    keys = [
        f"{category}|{strategy}|{action}|{emission_status}",
        f"{category}|{strategy}|{action}", f"{category}|{action}", action, "global",
    ]
    aliases = {
        "prior_probability": "mean_calibrated_prior_probability",
        "target_channel_probability": "mean_calibrated_target_probability",
        "observation_probability": "mean_calibrated_observation_probability",
    }
    minimum = int(calibration.get("min_support", 1))
    for level, key in enumerate(keys):
        entry = buckets.get(key)
        if not isinstance(entry, dict) or int(entry.get("support", 0)) < minimum:
            continue
        value = entry.get(probability_name, entry.get(aliases[probability_name]))
        if value is not None:
            return clamp(float(value)), int(entry["support"]), key, level
    return None, None, None, None


def _target_channel_exact(
    raw: str, request_text: str, emission_record: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    if not raw or not isinstance(emission_record, dict):
        return False, None
    status = str(emission_record.get("emission_status") or "")
    if status not in {"emitted", "merged_with_equivalent_unit"}:
        return False, None
    emitted = normalize_text(emission_record.get("emitted_text"))
    if emitted and _contains_complete_value(raw, emitted):
        return True, "current_mention_emitted_text_contains_raw"
    span = emission_record.get("request_span")
    if isinstance(span, (list, tuple)) and len(span) == 2:
        try:
            request_slice = normalize_text(request_text[int(span[0]):int(span[1])])
        except (TypeError, ValueError):
            request_slice = ""
        if request_slice and _contains_complete_value(raw, request_slice):
            return True, "current_mention_request_span_contains_raw"
    return False, None


def _same_entity_explanation(
    unit: dict[str, Any], allocated_unit: dict[str, Any], entity_mentions: list[dict[str, Any]] | None,
) -> tuple[list[str], list[str]]:
    current_id = str(allocated_unit.get("mention_id") or allocated_unit.get("unit_id") or unit.get("id") or "")
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    ids, actions = [], []
    for mention in entity_mentions or []:
        mention_id = str(mention.get("mention_id") or mention.get("unit_id") or mention.get("id") or "")
        action = normalize_action(mention.get("action", "local"))
        if mention_id != current_id and raw and normalize_text(mention.get("raw_content")) == raw and parse_bool(
            mention.get("visible_to_cloud"), default=action != "local"
        ):
            ids.append(mention_id); actions.append(action)
    return ids, actions


def _cloud_observation_context(value: Any) -> list[dict[str, Any]]:
    """Return the visible-unit context from a CloudObservation compatibility shape."""

    if value is None:
        return []
    payload = value.to_dict() if hasattr(value, "to_dict") else value
    if not isinstance(payload, dict):
        return []
    visible = payload.get("visible_information_units", [])
    return [dict(item) for item in visible if isinstance(item, dict)]


def normalized_residual_over_direct(
    observation_probability: float | None,
    direct_visibility: float,
    *,
    epsilon: float = 1e-8,
) -> float | None:
    """Return the paper's normalized recovery residual R_i."""

    if observation_probability is None:
        return None
    direct = clamp(direct_visibility)
    return clamp(max(0.0, clamp(observation_probability) - direct) / (1.0 - direct + epsilon))



def estimate_fast_recoverability_v2(
    unit: dict[str, Any], allocated_unit: dict[str, Any], *,
    task: dict[str, Any] | None = None, cloud_request_text: str | None = None,
    cloud_observation: dict[str, Any] | None = None, emission_record: dict[str, Any] | None = None,
    all_units: list[dict[str, Any]] | None = None, all_allocated_units: list[dict[str, Any]] | None = None,
    entity_mentions: list[dict[str, Any]] | None = None, direct_visibility: float | None = None,
    direct_visibility_metadata: dict[str, Any] | None = None,
    request_boundary_evidence: RequestBoundaryEvidence | dict[str, Any] | None = None,
    attacker_knowledge: Any | None = None, actual_candidate_count: int | None = None,
    calibration: dict[str, Any] | None = None, config: Any | None = None, mode: str = "final",
) -> RecoverabilityEstimate:
    del all_units, all_allocated_units
    if hasattr(emission_record, "to_dict"):
        emission_record = emission_record.to_dict()
    legacy, legacy_metadata = _legacy_estimate(unit, allocated_unit)
    warnings: list[str] = []
    action = normalize_action(allocated_unit.get("action", "local"))
    strict = _get(config, "recoverability_unknown_strategy_policy", "warn") == "error"
    if action not in {"local", "abstract", "obfuscate", "disclose"}:
        if strict:
            raise ValueError(f"unknown_action:{allocated_unit.get('action')}")
        warnings.append(f"unknown_action:{allocated_unit.get('action')}"); action = "unknown"
    transform = transform_metadata(allocated_unit)
    strategy_value = transform.get("strategy", "")
    strategy_entry, strategy, aliased = resolve_recoverability_strategy(strategy_value)
    if strategy_entry is None:
        message = f"unknown_recoverability_strategy:{strategy_value or '<empty>'}"
        if strict: raise ValueError(message)
        warnings.append(message)
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    request_text = str(cloud_request_text or "")
    use_actual_request = bool(_get(config, "recoverability_use_actual_request", True))
    strict_request_boundary = bool(_get(config, "strict_request_aware_recoverability", False))
    actual_request_available = cloud_request_text is not None and mode == "final" and use_actual_request
    emission_status = str((emission_record or {}).get("emission_status") or "unavailable")
    category = str(unit.get("semantic_category", allocated_unit.get("semantic_category", "unknown")) or "unknown")
    configured_max = _positive_int(_get(attacker_knowledge, "max_candidates"))
    actual_count = _positive_int(actual_candidate_count or _get(attacker_knowledge, "actual_candidate_count"))
    uniform_proxy = 1.0 / configured_max if configured_max else None
    profile_id = _get(attacker_knowledge, "profile_id", _get(config, "recoverability_attacker_profile_id"))

    if mode == "final" and use_actual_request and cloud_request_text is None:
        message = "request_aware_recoverability_missing_final_request"
        if strict_request_boundary:
            raise ValueError(
                "Request-aware Recoverability requires the final minimal_cloud_request in final mode"
            )
        warnings.append(message)
    if mode == "final" and use_actual_request and emission_record is None:
        message = "request_aware_recoverability_missing_emission_manifest"
        if strict_request_boundary:
            raise ValueError(
                "Request-aware Recoverability requires an emission_manifest record in final mode"
            )
        warnings.append(message)

    evidence: RequestBoundaryEvidence | None
    if isinstance(request_boundary_evidence, RequestBoundaryEvidence):
        evidence = request_boundary_evidence
    elif isinstance(request_boundary_evidence, dict):
        evidence = RequestBoundaryEvidence(**request_boundary_evidence)
    else:
        evidence = evidence_from_direct_visibility(direct_visibility_metadata)
    if evidence is None and actual_request_available:
        # Compatibility for standalone callers; the formal Fast path always
        # supplies Direct evidence.
        fallback_raw = bool(raw and _contains_complete_value(raw, normalize_text(request_text)))
        evidence = RequestBoundaryEvidence(fallback_raw, fallback_raw, 0.0, True, match_reason="standalone_fallback")
        warnings.append("standalone_boundary_evidence_fallback")
    boundary_checked = bool(evidence and evidence.request_boundary_checked)
    observation_exact = bool(evidence and evidence.raw_in_request)
    explaining_ids, explaining_actions = _same_entity_explanation(unit, allocated_unit, entity_mentions)
    current_entity_id = str(
        allocated_unit.get("entity_group_id") or unit.get("entity_group_id") or ""
    )
    cloud_visible_context = _cloud_observation_context(cloud_observation)
    cloud_context_ids = [
        str(item.get("mention_id") or item.get("id") or "")
        for item in cloud_visible_context
        if current_entity_id
        and str(item.get("entity_group_id") or "") == current_entity_id
        and str(item.get("content") or item.get("emitted_text") or "")
        and raw
        and _contains_complete_value(
            raw, normalize_text(item.get("content") or item.get("emitted_text"))
        )
    ]
    use_entity_context = bool(_get(config, "recoverability_use_entity_context", True))
    if not use_entity_context:
        explaining_ids, explaining_actions = [], []
        cloud_context_ids = []
    same_entity = observation_exact and bool(explaining_ids or cloud_context_ids)
    target_exact, target_exact_reason = _target_channel_exact(raw, request_text, emission_record)
    visible_parent = observation_exact and emission_status == "emitted_via_visible_parent"

    prior, prior_support, prior_key, prior_backoff = _calibration_lookup(
        calibration, "prior_probability", category=category, strategy=strategy, action=action, emission_status=emission_status,
    )
    prior_calibrated = prior is not None
    if prior_calibrated:
        prior_kind, prior_source = "hierarchical_calibrated_proxy", "fast_calibration_artifact"
    elif actual_count:
        prior, prior_kind, prior_source = 1.0 / actual_count, "uncalibrated_closed_set", "actual_candidate_uniform_prior"
    else:
        prior_kind, prior_source = "uniform_max_candidate_proxy" if uniform_proxy is not None else "unavailable", None

    target, target_support, target_key, target_backoff = _calibration_lookup(
        calibration, "target_channel_probability", category=category, strategy=strategy, action=action, emission_status=emission_status,
    )
    target_calibrated = target is not None
    if target_calibrated:
        target_kind, target_source = "hierarchical_calibrated_proxy", "fast_calibration_artifact"
    elif target_exact:
        target, target_kind, target_source = 1.0, "deterministic", target_exact_reason
    elif strategy_entry is not None:
        target = strategy_entry.legacy_prior
        if target >= 1.0: target = 0.95
        if action == "local" and target <= 0.0: target = 0.05
        target_kind, target_source = "strategy_proxy", "uncalibrated_strategy_proxy"
    else:
        target_kind, target_source = "unavailable", None

    observation = None
    observation_support = observation_key = observation_backoff = None
    observation_calibrated = False
    observation_kind, source = "unavailable", "observation_unavailable_without_actual_request"
    full_context_modeled = False
    if mode == "candidate_precompute":
        actual_request_available = False; boundary_checked = False
        source = "candidate_precompute_target_channel_only"
    elif actual_request_available and observation_exact:
        observation, observation_kind = 1.0, "deterministic"
        source = "same_entity_visible_elsewhere" if same_entity else "deterministic_actual_request_visibility"
        observation_calibrated = True
        observation_key, observation_support, observation_backoff = "deterministic", 1, 0
        full_context_modeled = True
    elif actual_request_available:
        observation, observation_support, observation_key, observation_backoff = _calibration_lookup(
            calibration, "observation_probability", category=category, strategy=strategy, action=action, emission_status=emission_status,
        )
        observation_calibrated = observation is not None
        if observation_calibrated:
            observation_kind, source, full_context_modeled = "hierarchical_calibrated_proxy", "fast_calibration_full_observation", True
        elif target is not None:
            observation, observation_kind = target, "copied_target_proxy"
            source = "local_hidden_request_aware_proxy" if action == "local" else "uncalibrated_observation_proxy"
        if action == "disclose" and not target_exact:
            warnings.extend(["disclose_not_observed_in_target_channel", "disclose_not_observed_in_request"])
        if parse_bool(transform.get("preserves_exact_value"), False) and not target_exact:
            warnings.extend(["exact_preserving_not_observed_in_target_channel", "exact_preserving_not_observed_in_request"])

    epsilon = float(_get(config, "epsilon", 1e-8))
    signed_context = observation - target if observation is not None and target is not None else None
    context_gain = max(0.0, signed_context) if signed_context is not None else None
    normalized_context = context_gain / (1.0 - target + epsilon) if context_gain is not None and target is not None else None
    signed_prior = observation - prior if observation is not None and prior is not None else None
    prior_gain = max(0.0, signed_prior) if signed_prior is not None else None
    normalized_prior = prior_gain / (1.0 - prior + epsilon) if prior_gain is not None and prior is not None else None
    direct = clamp(direct_visibility or 0.0)
    absolute_residual = max(0.0, observation - direct) if observation is not None else None
    normalized_residual = normalized_residual_over_direct(observation, direct, epsilon=epsilon)
    confidence = observation_support / (observation_support + 10.0) if observation_support is not None else None
    evidence_explaining_ids = list(dict.fromkeys(explaining_ids + cloud_context_ids))
    if evidence is not None and evidence_explaining_ids:
        evidence = RequestBoundaryEvidence(
            raw_in_request=evidence.raw_in_request,
            full_raw_match=evidence.full_raw_match,
            partial_coverage=evidence.partial_coverage,
            request_boundary_checked=evidence.request_boundary_checked,
            match_spans=evidence.match_spans,
            match_reason=evidence.match_reason,
            generic_collision=evidence.generic_collision,
            explaining_mentions=tuple(evidence_explaining_ids),
        )
    metadata = {
        "recoverability_mode": "request_aware_v2", "estimation_mode": mode,
        "legacy_metadata": legacy_metadata, "strategy": strategy, "raw_strategy": str(strategy_value or ""),
        "strategy_registered": strategy_entry is not None, "strategy_aliased": aliased,
        "strategy_metadata": strategy_entry.to_dict() if strategy_entry else None,
        "prior_source": prior_source, "target_channel_source": target_source,
        "emission_status": emission_status, "target_exact_reason": target_exact_reason,
        "request_boundary_evidence": evidence.to_dict() if evidence else None,
        "explaining_mention_ids": explaining_ids, "explaining_actions": explaining_actions,
        "entity_group_id": allocated_unit.get("entity_group_id", unit.get("entity_group_id")),
        "cloud_observation_visible_context_count": len(cloud_visible_context),
        "cloud_observation_same_entity_visible_ids": cloud_context_ids,
        "task_domain": (task or {}).get("domain"), "uncalibrated_proxy": not observation_calibrated,
        "observation_recoverability_available": observation is not None,
        "request_aware_data_available": bool(actual_request_available and boundary_checked and emission_record is not None),
        "request_aware_fallback_used": bool(
            mode == "final"
            and use_actual_request
            and observation is not None
            and not (actual_request_available and boundary_checked and emission_record is not None)
        ),
        "request_aware_fallback_reason": (
            "missing_final_request"
            if mode == "final" and use_actual_request and cloud_request_text is None
            else "missing_emission_manifest"
            if mode == "final" and use_actual_request and emission_record is None
            else None
        ),
        "request_aware_fallback_source": source if mode == "final" and use_actual_request else None,
        "field_semantics": {
            "recovery_gain_over_prior": "positive_part_of_signed_prior_delta",
            "residual_over_direct": "normalized_residual_over_direct",
        },
    }
    return RecoverabilityEstimate(
        legacy_proxy=legacy, prior_probability=prior, prior_proxy=uniform_proxy,
        configured_uniform_prior_proxy=uniform_proxy,
        target_channel_probability=target, observation_probability=observation,
        signed_context_delta=signed_context, contextual_recovery_gain=context_gain,
        normalized_contextual_gain=normalized_context, signed_prior_delta=signed_prior,
        recovery_gain_over_prior=prior_gain, normalized_recovery_gain_over_prior=normalized_prior,
        absolute_residual_over_direct=absolute_residual,
        normalized_residual_over_direct=normalized_residual, residual_over_direct=normalized_residual,
        prior_estimate_kind=prior_kind, target_estimate_kind=target_kind,
        observation_estimate_kind=observation_kind, mode=mode, source=source,
        prior_calibrated=prior_calibrated, target_channel_calibrated=target_calibrated,
        observation_calibrated=observation_calibrated, closed_set=bool(actual_count),
        configured_max_candidates=configured_max, actual_candidate_count=actual_count,
        actual_request_available=actual_request_available,
        emission_manifest_available=emission_record is not None,
        request_boundary_checked=boundary_checked, target_exact_visible=target_exact,
        observation_exact_visible=observation_exact, same_entity_visible_elsewhere=same_entity,
        visible_parent_exposure=visible_parent, full_observation_context_modeled=full_context_modeled,
        attacker_profile_id=profile_id,
        calibration_version=str(calibration.get("version")) if calibration else None,
        prior_calibration_key=prior_key, target_calibration_key=target_key,
        observation_calibration_key=observation_key,
        prior_support_count=prior_support, target_support_count=target_support,
        observation_support_count=observation_support,
        prior_backoff_level=prior_backoff, target_backoff_level=target_backoff,
        observation_backoff_level=observation_backoff, confidence=confidence,
        warnings=list(dict.fromkeys(warnings)), metadata=metadata,
    )
