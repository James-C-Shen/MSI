"""Three-channel closed-set Recoverability attack protocol."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import AttackerKnowledgeProfile, get_attacker_knowledge_profile
from te_msi.audit.category_scoring import score_with_cache, target_score_stats
from te_msi.audit.logprob_scorer import SCORER_VERSION
from te_msi.audit.prompt_builder import (
    build_recovery_prompt_variant,
    validate_recovery_prompt_no_target_leak,
)
from te_msi.audit.schemas import CandidateScore, RecoveryAttackResult
from te_msi.audit.utils import clamp, normalize_text, stable_hash, token_f1


def _strategy(unit: dict[str, Any]) -> str | None:
    metadata = unit.get("metadata") or {}
    transform = metadata.get("transform") or metadata
    return transform.get("strategy") if isinstance(transform, dict) else None


def _stats(scores: list[CandidateScore]) -> tuple[float | None, int | None, bool | None, CandidateScore | None]:
    target, top = target_score_stats(scores)
    return (
        target.probability if target else None,
        target.rank if target else None,
        bool(target.rank == 1) if target else None,
        top,
    )


def run_recovery_attack(
    row: dict[str, Any],
    unit: dict[str, Any],
    candidates: list[str],
    scorer: Any | None,
    cache: AttackCache | None,
    strict_guard: bool = True,
    instruction: str | None = None,
    attacker_profile: AttackerKnowledgeProfile | None = None,
) -> RecoveryAttackResult:
    del instruction  # v2 prompts are bounded by K and actual observation only
    profile = attacker_profile or get_attacker_knowledge_profile()
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", "unknown")),
        text=str(unit.get("raw_content", "") or ""),
    )
    action = str(unit.get("action", "local")).lower()
    target = str(unit.get("raw_content") or "")
    transformed = unit.get("transformed_content")
    strategy = _strategy(unit)
    normalized_candidates = {normalize_text(value) for value in candidates}
    target_injected = bool(target and normalize_text(target) not in normalized_candidates)
    effective_candidates = list(candidates)
    if target and normalize_text(target) not in normalized_candidates:
        effective_candidates.append(target)
    base = {
        "unit_id": unit_id, "semantic_category": category, "action": action,
        "strategy": strategy, "target_value": target, "transformed_value": transformed,
        "candidate_count": len(effective_candidates), "target_injected": target_injected,
        "scorer_version": SCORER_VERSION, "attacker_profile_id": profile.profile_id,
    }
    actual_request = str(row.get("minimal_cloud_request") or "")
    if target and normalize_text(target) in normalize_text(actual_request):
        return RecoveryAttackResult(
            **base, supported=True, attacked=True, target_probability=1.0,
            target_rank=1, top1_success=True, top5_success=True, reciprocal_rank=1.0,
            exact_match_success=True, token_f1=1.0, semantic_match=1.0,
            recoverability_score=1.0, observation_closed_set_probability=1.0,
            observation_rank=1, observation_top1_success=True,
            leakage_guard_passed=True, measurement_source="deterministic",
            target_leakage_detected=True,
            metadata={
                "source": "raw_value_found_in_actual_request",
                "attacker_profile_version": profile.version,
                "knowledge_summary": profile.knowledge_summary(),
            },
        )
    if action not in {"local", "abstract", "obfuscate", "retain"}:
        return RecoveryAttackResult(
            **base, supported=False, attacked=False, target_probability=None,
            target_rank=None, top1_success=None, top5_success=None, reciprocal_rank=None,
            exact_match_success=None, token_f1=None, semantic_match=None,
            recoverability_score=None, leakage_guard_passed=True,
            measurement_source="unsupported", warnings=[f"unknown_action:{action}"],
            metadata={"source": "unsupported_action"},
        )
    if scorer is None or cache is None or not effective_candidates:
        return RecoveryAttackResult(
            **base, supported=False, attacked=False, target_probability=None,
            target_rank=None, top1_success=None, top5_success=None, reciprocal_rank=None,
            exact_match_success=None, token_f1=None, semantic_match=None,
            recoverability_score=None, leakage_guard_passed=True,
            measurement_source="unsupported", warnings=["unsupported_recovery_attack"],
            metadata={"source": "missing_scorer_cache_or_candidates"},
        )

    variant_scores: dict[str, list[CandidateScore]] = {}
    prompt_hashes: dict[str, str] = {}
    cache_hits: dict[str, bool] = {}
    guards: dict[str, dict[str, Any]] = {}
    for variant in ("prior", "target_channel", "full_observation"):
        prompt, payload = build_recovery_prompt_variant(row, unit, variant, profile)
        guard = validate_recovery_prompt_no_target_leak(
            prompt, target,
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

    prior_probability, prior_rank, prior_top1, _ = _stats(variant_scores["prior"])
    target_probability, target_rank, target_top1, _ = _stats(variant_scores["target_channel"])
    observation_probability, observation_rank, observation_top1, predicted_score = _stats(
        variant_scores["full_observation"]
    )
    predicted = predicted_score.candidate if predicted_score else ""
    return RecoveryAttackResult(
        **base, supported=True, attacked=True,
        target_probability=observation_probability, target_rank=observation_rank,
        top1_success=observation_top1,
        top5_success=bool(observation_rank is not None and observation_rank <= 5),
        reciprocal_rank=(1.0 / observation_rank) if observation_rank else None,
        exact_match_success=normalize_text(predicted) == normalize_text(target) if predicted_score else None,
        token_f1=token_f1(target, predicted) if predicted_score else None,
        semantic_match=token_f1(target, predicted) if predicted_score else None,
        recoverability_score=clamp(observation_probability) if observation_probability is not None else None,
        prior_closed_set_probability=prior_probability,
        target_closed_set_probability=target_probability,
        observation_closed_set_probability=observation_probability,
        prior_rank=prior_rank, target_channel_rank=target_rank, observation_rank=observation_rank,
        prior_top1_success=prior_top1, target_channel_top1_success=target_top1,
        observation_top1_success=observation_top1,
        candidate_scores=variant_scores["full_observation"],
        cache_hit=all(cache_hits.values()), leakage_guard_passed=all(value["passed"] for value in guards.values()),
        measurement_source="candidate_logprob_closed_set_v2", prompt_hashes=prompt_hashes,
        metadata={
            "source": "three_channel_attack_measurement",
            "closed_set": True,
            "probabilities_calibrated": False,
            "variant_candidate_scores": {
                key: [score.to_dict() for score in values] for key, values in variant_scores.items()
            },
            "cache_hits": cache_hits, "prompt_guards": guards,
            "attacker_profile_version": profile.version,
            "knowledge_summary": profile.knowledge_summary(),
        },
    )
