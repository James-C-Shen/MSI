from __future__ import annotations

from te_msi.audit.reranker import AuditTIEReranker


class _AuditResult:
    def __init__(self, total: float) -> None:
        self.total = total

    def to_dict(self) -> dict:
        return {
            "estimator": "audit_tie_v0",
            "total_exposure": self.total,
            "metadata": {"complete": True},
            "warnings": [],
        }


class _StubAuditEstimator:
    def estimate(self, row):
        actions = {
            unit["unit_id"]: unit["action"]
            for unit in row["allocation_policy"]["allocated_units"]
        }
        # Deliberately disagree with Fast-TIE order: the second candidate is
        # safer according to the attack measurement.
        return _AuditResult(0.8 if actions["I1"] == "abstract" else 0.2)


def _candidate(rank: int, action: str, fast_exposure: float) -> dict:
    return {
        "fast_tie_rank": rank,
        "feasible_discovery_rank": 3 - rank,
        "allocation_policy": {
            "allocated_units": [{"unit_id": "I1", "action": action}],
        },
        "fast_tie": {"total_exposure": fast_exposure},
        "utility": {"utility": 0.9, "passed": True},
    }


def test_audit_reranker_selects_lowest_audit_exposure() -> None:
    result = AuditTIEReranker(_StubAuditEstimator()).rerank(
        {"sample_id": "s1", "information_units": []},
        [_candidate(1, "abstract", 0.1), _candidate(2, "retain", 0.2)],
    )

    assert result["selected_fast_tie_rank"] == 2
    assert result["selected_feasible_discovery_rank"] == 1
    assert result["selected_audit_tie"]["total_exposure"] == 0.2
    assert result["candidate_count"] == 2
