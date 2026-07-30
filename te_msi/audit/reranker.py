"""Audit-TIE reranking for Fast-TIE-feasible search candidates."""

from __future__ import annotations

import math
from typing import Any


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _candidate_utility(candidate: dict[str, Any]) -> float:
    utility = candidate.get("utility") or {}
    if isinstance(utility, dict):
        value = utility.get("utility")
        if _finite(value):
            return float(value)
    return 0.0


def _candidate_fast_exposure(candidate: dict[str, Any]) -> float:
    fast_tie = candidate.get("fast_tie") or {}
    if isinstance(fast_tie, dict) and _finite(fast_tie.get("total_exposure")):
        return float(fast_tie["total_exposure"])
    return float("inf")


class AuditTIEReranker:
    """Evaluate and rerank a bounded set of Fast-TIE-feasible candidates.

    The searcher remains responsible for finding candidates. This class only
    performs the expensive second-stage Audit-TIE measurement and therefore
    does not change the search queue or its utility constraint.
    """

    def __init__(self, estimator: Any, strict: bool = True) -> None:
        self.estimator = estimator
        self.strict = bool(strict)
        self.calls = 0

    def rerank(
        self,
        base_row: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not candidates:
            raise ValueError("Audit-TIE reranking requires at least one search candidate")

        evaluations: list[dict[str, Any]] = []
        for candidate in candidates:
            candidate_row = dict(base_row)
            for key in (
                "allocation_policy",
                "cloud_observation",
                "minimal_cloud_request",
                "cloud_response",
                "final_response",
                "fast_tie",
                "utility",
            ):
                candidate_row[key] = candidate.get(key)
            audit = self.estimator.estimate(candidate_row).to_dict()
            self.calls += 1
            total = audit.get("total_exposure")
            complete = bool((audit.get("metadata") or {}).get("complete", True))
            if self.strict and not _finite(total):
                raise ValueError(
                    "Audit-TIE could not produce a complete score for candidate "
                    f"{candidate.get('fast_tie_rank')}: {audit.get('warnings', [])}"
                )
            evaluations.append(
                {
                    "fast_tie_rank": candidate.get("fast_tie_rank"),
                    "feasible_discovery_rank": candidate.get("feasible_discovery_rank"),
                    "fast_tie_total_exposure": _candidate_fast_exposure(candidate),
                    "utility": _candidate_utility(candidate),
                    "audit_tie": audit,
                    "audit_complete": complete,
                    "candidate": candidate,
                }
            )

        valid = [item for item in evaluations if _finite((item["audit_tie"] or {}).get("total_exposure"))]
        if not valid:
            if self.strict:
                raise ValueError("Audit-TIE produced no finite candidate score")
            selected = evaluations[0]
            fallback = "fast_tie_first_candidate"
        else:
            valid.sort(
                key=lambda item: (
                    float(item["audit_tie"]["total_exposure"]),
                    float(item["fast_tie_total_exposure"]),
                    -float(item["utility"]),
                )
            )
            for audit_rank, item in enumerate(valid, start=1):
                item["audit_rank"] = audit_rank
            selected = valid[0]
            fallback = None

        for item in evaluations:
            item["selected"] = item is selected

        return {
            "selected_candidate": selected["candidate"],
            "selected_audit_tie": selected["audit_tie"],
            "selected_fast_tie_rank": selected.get("fast_tie_rank"),
            "selected_feasible_discovery_rank": selected.get("feasible_discovery_rank"),
            "selected_audit_rank": selected.get("audit_rank", 1),
            "candidate_count": len(evaluations),
            "finite_candidate_count": len(valid),
            "fallback": fallback,
            "candidate_evaluations": evaluations,
        }
