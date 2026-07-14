"""Ranking-oriented metrics for dependency prediction."""

from __future__ import annotations

import math

from te_msi.categories import normalize_semantic_category

IDENTITY_CATEGORIES = {
    "person_name", "phone_number", "email_address", "id_doc",
    "account_number", "address", "username",
}
HARD_SLOT_CATEGORIES = {
    "task_goal",
    "route_origin",
    "route_destination",
    "destination",
    "travel_date",
    "duration",
    "budget",
    "departure_time",
}


def _as_list(values) -> list[float]:
    return [float(v) for v in values]


def _rank(values: list[float]) -> list[float]:
    sorted_pairs = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(sorted_pairs):
        j = i
        while j + 1 < len(sorted_pairs) and sorted_pairs[j + 1][1] == sorted_pairs[i][1]:
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[sorted_pairs[k][0]] = avg
        i = j + 1
    return ranks


def spearman_corr(y_true, y_pred) -> float:
    true = _as_list(y_true)
    pred = _as_list(y_pred)
    if len(true) < 2 or len(true) != len(pred):
        return 0.0
    rt = _rank(true)
    rp = _rank(pred)
    mt = sum(rt) / len(rt)
    mp = sum(rp) / len(rp)
    num = sum((a - mt) * (b - mp) for a, b in zip(rt, rp))
    den_t = math.sqrt(sum((a - mt) ** 2 for a in rt))
    den_p = math.sqrt(sum((b - mp) ** 2 for b in rp))
    if den_t == 0 or den_p == 0:
        return 0.0
    return num / (den_t * den_p)


def kendall_tau(y_true, y_pred) -> float:
    true = _as_list(y_true)
    pred = _as_list(y_pred)
    if len(true) < 2 or len(true) != len(pred):
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            a = true[i] - true[j]
            b = pred[i] - pred[j]
            if a == 0 or b == 0:
                continue
            if a * b > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 0.0


def ndcg_at_k(y_true, y_pred, k: int = 5) -> float:
    true = _as_list(y_true)
    pred = _as_list(y_pred)
    if not true or len(true) != len(pred):
        return 0.0
    k = min(k, len(true))

    def dcg(order: list[int]) -> float:
        return sum((2 ** true[idx] - 1) / math.log2(rank + 2) for rank, idx in enumerate(order[:k]))

    pred_order = sorted(range(len(pred)), key=lambda idx: pred[idx], reverse=True)
    ideal_order = sorted(range(len(true)), key=lambda idx: true[idx], reverse=True)
    ideal = dcg(ideal_order)
    return dcg(pred_order) / ideal if ideal > 0 else 0.0


def topk_recall(y_true, y_pred, k: int = 5, threshold: float = 0.7) -> float:
    true = _as_list(y_true)
    pred = _as_list(y_pred)
    relevant = {idx for idx, value in enumerate(true) if value >= threshold}
    if not relevant:
        return 0.0
    top = set(sorted(range(len(pred)), key=lambda idx: pred[idx], reverse=True)[:k])
    return len(relevant & top) / len(relevant)


def _category(unit) -> str:
    if isinstance(unit, dict):
        return normalize_semantic_category(
            unit.get("semantic_category", unit.get("category", "unknown")),
            text=str(unit.get("raw_content", unit.get("text", "")) or ""),
        )
    return normalize_semantic_category(
        getattr(unit, "semantic_category", getattr(unit, "category", "unknown")),
        text=str(getattr(unit, "raw_content", getattr(unit, "text", "")) or ""),
    )


def identity_suppression_accuracy(units, y_pred, threshold: float = 0.1) -> float | None:
    pairs = [(unit, float(score)) for unit, score in zip(units, y_pred) if _category(unit) in IDENTITY_CATEGORIES]
    if not pairs:
        return None
    return sum(score <= threshold for _, score in pairs) / len(pairs)


def hard_slot_recall(units, y_pred, threshold: float = 0.6) -> float:
    pairs = [(unit, float(score)) for unit, score in zip(units, y_pred) if _category(unit) in HARD_SLOT_CATEGORIES]
    if not pairs:
        return 0.0
    return sum(score >= threshold for _, score in pairs) / len(pairs)
