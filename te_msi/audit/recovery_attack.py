"""Recovery attack for abstracted and obfuscated information units."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.category_scoring import score_with_cache, target_score_stats
from te_msi.audit.leakage_guard import check_attack_context
from te_msi.audit.prompt_builder import build_recovery_prompt
from te_msi.audit.schemas import RecoveryAttackResult
from te_msi.audit.utils import clamp, normalize_text, token_f1


def _strategy(unit: dict[str, Any]) -> str | None:
    metadata = unit.get("metadata") or {}
    transform = metadata.get("transform") or metadata
    return transform.get("strategy") if isinstance(transform, dict) else None


def _is_exact(unit: dict[str, Any]) -> bool:
    metadata = unit.get("metadata") or {}
    transform = metadata.get("transform") or metadata
    return bool(
        transform.get("preserves_exact_value")
        or normalize_text(unit.get("raw_content")) == normalize_text(unit.get("transformed_content"))
    )


def run_recovery_attack(
    row: dict[str, Any],
    unit: dict[str, Any],
    candidates: list[str],
    scorer: Any | None,
    cache: AttackCache | None,
    strict_guard: bool = True,
    instruction: str | None = None,
) -> RecoveryAttackResult:
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", "unknown")),
        text=str(unit.get("raw_content", "") or ""),
    )
    action = str(unit.get("action", "local"))
    target = str(unit.get("raw_content") or "")
    transformed = unit.get("transformed_content")
    strategy = _strategy(unit)
    base = {
        "unit_id": unit_id,
        "semantic_category": category,
        "action": action,
        "strategy": strategy,
        "target_value": target,
        "transformed_value": transformed,
        "candidate_count": len(candidates),
    }
    if action == "retain":
        return RecoveryAttackResult(**base, supported=True, attacked=False, target_probability=1.0,
                                    target_rank=1, top1_success=True, top5_success=True, reciprocal_rank=1.0,
                                    exact_match_success=True, token_f1=1.0, semantic_match=1.0,
                                    recoverability_score=1.0, leakage_guard_passed=True,
                                    measurement_source="deterministic",
                                    metadata={"source": "deterministic_retain"})
    if action == "local":
        return RecoveryAttackResult(**base, supported=True, attacked=False, target_probability=0.0,
                                    target_rank=None, top1_success=False, top5_success=False, reciprocal_rank=0.0,
                                    exact_match_success=False, token_f1=0.0, semantic_match=0.0,
                                    recoverability_score=0.0, leakage_guard_passed=True,
                                    measurement_source="deterministic",
                                    metadata={"source": "not_directly_observed"})
    if _is_exact(unit):
        return RecoveryAttackResult(**base, supported=True, attacked=False, target_probability=1.0,
                                    target_rank=1, top1_success=True, top5_success=True, reciprocal_rank=1.0,
                                    exact_match_success=True, token_f1=1.0, semantic_match=1.0,
                                    recoverability_score=1.0, leakage_guard_passed=True,
                                    measurement_source="deterministic",
                                    metadata={"source": "deterministic_exact_preservation"})
    if action not in {"abstract", "obfuscate"} or scorer is None or cache is None or not candidates:
        return RecoveryAttackResult(**base, supported=False, attacked=False, target_probability=None,
                                    target_rank=None, top1_success=None, top5_success=None, reciprocal_rank=None,
                                    exact_match_success=None, token_f1=None, semantic_match=None,
                                    recoverability_score=None, leakage_guard_passed=True,
                                    measurement_source="unsupported",
                                    warnings=["unsupported_recovery_attack"], metadata={"source": "unsupported"})
    prompt_text, payload = build_recovery_prompt(row, unit, instruction)
    # A transform or another visible unit can expose the target verbatim. That
    # is a deterministic recovery path, not a valid LM scoring context. Record
    # it as full recovery and skip the scorer instead of aborting the sample.
    guard = check_attack_context(target, prompt_text, payload, strict=False)
    if not guard.passed:
        target_leak = any(reason.startswith("target_value_found_") for reason in guard.reasons)
        if target_leak:
            return RecoveryAttackResult(
                **base,
                supported=True,
                attacked=True,
                target_probability=1.0,
                target_rank=1,
                top1_success=True,
                top5_success=True,
                reciprocal_rank=1.0,
                exact_match_success=True,
                token_f1=1.0,
                semantic_match=1.0,
                recoverability_score=1.0,
                candidate_scores=[],
                leakage_guard_passed=True,
                measurement_source="deterministic",
                target_leakage_detected=True,
                warnings=["deterministic_target_leakage"],
                metadata={
                    "source": "deterministic_target_leakage",
                    "guard": guard.to_dict(),
                },
            )
        if strict_guard:
            raise ValueError("Attack target leakage guard failed: " + "; ".join(guard.reasons))
    scores, cache_hit, cache_key = score_with_cache(
        scorer, cache, prompt_text, candidates, target, "recovery", category
    )
    target_score, top_score = target_score_stats(scores)
    probability = target_score.probability if target_score else None
    rank = target_score.rank if target_score else None
    predicted = top_score.candidate if top_score else ""
    return RecoveryAttackResult(
        **base,
        supported=True,
        attacked=True,
        target_probability=probability,
        target_rank=rank,
        top1_success=bool(rank == 1) if rank is not None else None,
        top5_success=bool(rank is not None and rank <= 5),
        reciprocal_rank=(1.0 / rank) if rank else None,
        exact_match_success=normalize_text(predicted) == normalize_text(target) if top_score else None,
        token_f1=token_f1(target, predicted) if top_score else None,
        semantic_match=token_f1(target, predicted) if top_score else None,
        recoverability_score=clamp(probability) if probability is not None else None,
        candidate_scores=scores,
        cache_hit=cache_hit,
        leakage_guard_passed=guard.passed,
        measurement_source="candidate_logprob",
        warnings=[],
        metadata={"source": "attack_measurement", "cache_key": cache_key, "guard": guard.to_dict()},
    )
