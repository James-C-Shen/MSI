"""Three-channel closed-set Recoverability attack protocol."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import AttackerKnowledgeProfile, get_attacker_knowledge_profile
from te_msi.audit.category_scoring import score_with_cache, target_score_stats
from te_msi.audit.logprob_scorer import SCORER_VERSION
from te_msi.audit.prompt_builder import build_recovery_prompt_variant, validate_recovery_prompt_no_target_leak
from te_msi.audit.recovery_calibration import apply_recovery_calibration
from te_msi.audit.schemas import CandidateScore, RecoveryAttackResult
from te_msi.audit.target_locator import build_target_locator
from te_msi.audit.utils import clamp, normalize_text, stable_hash, token_f1
from te_msi.exposure.direct_visibility import estimate_direct_visibility, normalize_action


def _strategy(unit: dict[str, Any]) -> str | None:
    metadata = unit.get("metadata") or {}
    transform = metadata.get("transform") or metadata
    return transform.get("strategy") if isinstance(transform, dict) else None


def _raw_boundary_visible(row: dict[str, Any], unit: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Use the Direct Visibility boundary implementation as audit authority."""
    _score, metadata = estimate_direct_visibility(
        unit,
        unit,
        cloud_request_text=str(row.get("minimal_cloud_request") or ""),
    )
    return metadata.get("raw_value_found_in_cloud_request") is True, metadata


def _channel_result(
    scores: list[CandidateScore],
    *,
    channel: str,
    category: str,
    calibration: dict[str, Any] | None,
) -> dict[str, Any]:
    target, top = target_score_stats(scores)
    target_index = next((index for index, score in enumerate(scores) if score.is_target), -1)
    result = apply_recovery_calibration(
        [score.mean_logprob for score in scores],
        target_index=target_index,
        channel=channel,
        semantic_category=category,
        artifact=calibration,
    )
    # Keep the scored candidate object useful for both raw and calibrated
    # analysis. Temperature scaling preserves ranking.
    from te_msi.audit.recovery_calibration import temperature_softmax
    calibrated_vector = temperature_softmax(
        [score.mean_logprob for score in scores], float(result["temperature"])
    )
    for index, score in enumerate(scores):
        if score.raw_softmax_probability is None:
            score.raw_softmax_probability = score.probability
        score.calibrated_probability = calibrated_vector[index] if result["calibrated"] else None
    return {
        **result,
        "raw_probability": (
            target.raw_softmax_probability if target and target.raw_softmax_probability is not None
            else target.probability if target else None
        ),
        "rank": target.rank if target else None,
        "top1": bool(target.rank == 1) if target else None,
        "top": top,
    }


def run_recovery_attack(
    row: dict[str, Any],
    unit: dict[str, Any],
    candidates: list[str],
    scorer: Any | None,
    cache: AttackCache | None,
    strict_guard: bool = True,
    instruction: str | None = None,
    attacker_profile: AttackerKnowledgeProfile | None = None,
    calibration: dict[str, Any] | None = None,
    configured_max_candidates: int | None = None,
) -> RecoveryAttackResult:
    del instruction  # v2 prompts are bounded by K and actual observation only
    profile = attacker_profile or get_attacker_knowledge_profile()
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", "unknown")),
        text=str(unit.get("raw_content", "") or ""),
    )
    action = normalize_action(unit.get("action", "local"))
    target = str(unit.get("raw_content") or "")
    transformed = unit.get("transformed_content")
    strategy = _strategy(unit)
    normalized_candidates = {normalize_text(value) for value in candidates}
    target_injected = bool(target and normalize_text(target) not in normalized_candidates)
    effective_candidates = list(candidates)
    if target_injected:
        effective_candidates.append(target)
    configured_max = int(configured_max_candidates or profile.max_candidates)
    actual_count = len({normalize_text(value) for value in effective_candidates if str(value).strip()})
    locator = build_target_locator(row, unit, mode=profile.locator_mode)
    base = {
        "unit_id": unit_id,
        "semantic_category": category,
        "action": action,
        "strategy": strategy,
        "target_value": target,
        "transformed_value": transformed,
        "candidate_count": actual_count,
        "configured_max_candidates": configured_max,
        "actual_candidate_count": actual_count or None,
        "target_injected": target_injected,
        "scorer_version": SCORER_VERSION,
        "attacker_profile_id": profile.profile_id,
        "target_locator": locator,
    }
    if action not in {"local", "abstract", "obfuscate", "retain"}:
        return RecoveryAttackResult(
            **base, supported=False, attacked=False, target_probability=None,
            target_rank=None, top1_success=None, top5_success=None, reciprocal_rank=None,
            exact_match_success=None, token_f1=None, semantic_match=None,
            recoverability_score=None, leakage_guard_passed=True,
            measurement_source="unsupported", warnings=[f"unknown_action:{action}"],
            metadata={"source": "unsupported_action"},
        )

    actual_request = str(row.get("minimal_cloud_request") or "")
    deterministic_observation, boundary_metadata = _raw_boundary_visible(row, unit)
    can_score = scorer is not None and cache is not None and bool(effective_candidates)
    if not can_score and not deterministic_observation:
        return RecoveryAttackResult(
            **base, supported=False, attacked=False, target_probability=None,
            target_rank=None, top1_success=None, top5_success=None, reciprocal_rank=None,
            exact_match_success=None, token_f1=None, semantic_match=None,
            recoverability_score=None, leakage_guard_passed=True,
            measurement_source="unsupported", warnings=["unsupported_recovery_attack"],
            metadata={"source": "missing_scorer_cache_or_candidates", "direct_boundary": boundary_metadata},
        )

    effective_calibration = calibration
    warnings: list[str] = []
    if calibration and calibration.get("attacker_profile_id") not in {None, profile.profile_id}:
        effective_calibration = None
        warnings.append("calibration_profile_mismatch")

    variants = ["prior", "target_channel"]
    if not deterministic_observation:
        variants.append("full_observation")
    variant_scores: dict[str, list[CandidateScore]] = {}
    channel_results: dict[str, dict[str, Any]] = {}
    prompt_hashes: dict[str, str] = {}
    cache_hits: dict[str, bool] = {}
    guards: dict[str, dict[str, Any]] = {}
    if can_score:
        for variant in variants:
            prompt, payload = build_recovery_prompt_variant(row, unit, variant, profile)
            guard = validate_recovery_prompt_no_target_leak(
                prompt,
                target,
                actual_request=actual_request if variant == "full_observation" else None,
                emitted_target_text=payload.get("emitted_target_text") if variant == "target_channel" else None,
            )
            guards[variant] = guard
            if strict_guard and not guard["passed"]:
                raise ValueError(f"Recovery prompt target leakage ({variant}): {guard['reason']}")
            prompt_hashes[variant] = stable_hash(prompt)
            scores, cache_hit, _ = score_with_cache(
                scorer, cache, prompt, effective_candidates, target,
                f"recovery_{variant}", category, profile.profile_id,
            )
            variant_scores[variant] = scores
            cache_hits[variant] = cache_hit
            channel_results[variant] = _channel_result(
                scores, channel=variant, category=category, calibration=effective_calibration,
            )
    else:
        warnings.append("prior_target_attack_unavailable")

    prior = channel_results.get("prior", {})
    target_channel = channel_results.get("target_channel", {})
    if deterministic_observation:
        observation = {
            "raw_probability": 1.0,
            "calibrated_probability": 1.0,
            "calibrated": True,
            "calibration_key": "deterministic",
            "calibration_support": 1,
            "calibration_backoff": "deterministic",
            "rank": 1,
            "top1": True,
            "top": None,
        }
    else:
        observation = channel_results.get("full_observation", {})

    predicted_score = observation.get("top")
    predicted = predicted_score.candidate if predicted_score else (target if deterministic_observation else "")
    raw_observation = observation.get("raw_probability")
    calibrated_observation = observation.get("calibrated_probability")
    selected_observation = calibrated_observation if observation.get("calibrated") else raw_observation
    observation_rank = observation.get("rank")
    source = (
        "deterministic_actual_request_visibility"
        if deterministic_observation else "candidate_logprob_closed_set_v2"
    )
    return RecoveryAttackResult(
        **base,
        supported=True,
        attacked=True,
        target_probability=selected_observation,
        target_rank=observation_rank,
        top1_success=observation.get("top1"),
        top5_success=bool(observation_rank is not None and observation_rank <= 5),
        reciprocal_rank=(1.0 / observation_rank) if observation_rank else None,
        exact_match_success=normalize_text(predicted) == normalize_text(target),
        token_f1=token_f1(target, predicted),
        semantic_match=token_f1(target, predicted),
        recoverability_score=clamp(selected_observation) if selected_observation is not None else None,
        prior_closed_set_probability=(prior.get("calibrated_probability") if prior.get("calibrated") else prior.get("raw_probability")),
        target_closed_set_probability=(target_channel.get("calibrated_probability") if target_channel.get("calibrated") else target_channel.get("raw_probability")),
        observation_closed_set_probability=selected_observation,
        raw_prior_closed_set_probability=prior.get("raw_probability"),
        raw_target_closed_set_probability=target_channel.get("raw_probability"),
        raw_observation_closed_set_probability=raw_observation,
        calibrated_prior_probability=prior.get("calibrated_probability") if prior.get("calibrated") else None,
        calibrated_target_probability=target_channel.get("calibrated_probability") if target_channel.get("calibrated") else None,
        calibrated_observation_probability=calibrated_observation if observation.get("calibrated") else None,
        prior_rank=prior.get("rank"),
        target_channel_rank=target_channel.get("rank"),
        observation_rank=observation_rank,
        prior_top1_success=prior.get("top1"),
        target_channel_top1_success=target_channel.get("top1"),
        observation_top1_success=observation.get("top1"),
        prior_calibrated=bool(prior.get("calibrated")),
        target_channel_calibrated=bool(target_channel.get("calibrated")),
        observation_calibrated=bool(observation.get("calibrated")),
        prior_calibration_key=prior.get("calibration_key"),
        target_calibration_key=target_channel.get("calibration_key"),
        observation_calibration_key=observation.get("calibration_key"),
        prior_support_count=prior.get("calibration_support"),
        target_support_count=target_channel.get("calibration_support"),
        observation_support_count=observation.get("calibration_support"),
        prior_backoff_level=prior.get("calibration_backoff"),
        target_backoff_level=target_channel.get("calibration_backoff"),
        observation_backoff_level=observation.get("calibration_backoff"),
        deterministic_observation=deterministic_observation,
        full_observation_model_called="full_observation" in variant_scores,
        candidate_scores=variant_scores.get("full_observation", []),
        cache_hit=bool(cache_hits) and all(cache_hits.values()),
        leakage_guard_passed=all(value["passed"] for value in guards.values()),
        measurement_source=source,
        prompt_hashes=prompt_hashes,
        target_leakage_detected=deterministic_observation,
        warnings=warnings,
        metadata={
            "source": source,
            "closed_set": bool(actual_count),
            "probabilities_calibrated": {
                "prior": bool(prior.get("calibrated")),
                "target_channel": bool(target_channel.get("calibrated")),
                "full_observation": bool(observation.get("calibrated")),
            },
            "variant_candidate_scores": {
                key: [score.to_dict() for score in values] for key, values in variant_scores.items()
            },
            "cache_hits": cache_hits,
            "prompt_guards": guards,
            "direct_boundary": boundary_metadata,
            "attacker_profile_version": profile.version,
            "knowledge_summary": profile.knowledge_summary(),
            "full_observation_skip_reason": "raw_visible" if deterministic_observation else None,
        },
    )
