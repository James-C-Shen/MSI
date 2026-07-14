"""One-to-one parser evaluation with separate span and category metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Callable

from te_msi.categories import normalize_semantic_category
from te_msi.privacy.privacy_risk import estimate_privacy_risk


IDENTITY_CATEGORIES = {"person_name", "phone_number", "email_address", "id_doc", "account_number", "address"}
MEDICAL_SENSITIVE_CATEGORIES = {"diagnosis", "medical_history", "medication", "lab_result", "symptom", "vital_sign", "allergy"}


def _span(unit: dict[str, Any]) -> tuple[int, int] | None:
    value = unit.get("span")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    start, end = int(value[0]), int(value[1])
    return (start, end) if end > start else None


def _category(unit: dict[str, Any]) -> str:
    return normalize_semantic_category(unit.get("semantic_category", unit.get("category", "unknown")), text=str(unit.get("raw_content", "")))


def span_iou(left: dict[str, Any], right: dict[str, Any]) -> float:
    a, b = _span(left), _span(right)
    if a is None or b is None:
        return 0.0
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union if union else 0.0


def _prf(tp: int, predicted: int, gold: int) -> dict[str, float | int]:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "predicted": predicted, "gold": gold, "precision": precision, "recall": recall, "f1": f1}


def _match(gold: list[dict[str, Any]], predicted: list[dict[str, Any]], score: Callable[[dict[str, Any], dict[str, Any]], float], minimum: float) -> list[tuple[int, int, float]]:
    candidates = [(score(g, p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(predicted)]
    used_gold: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for value, gi, pi in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if value < minimum or gi in used_gold or pi in used_pred:
            continue
        used_gold.add(gi)
        used_pred.add(pi)
        matches.append((gi, pi, value))
    return matches


def evaluate_parser_quality(
    gold: list[dict[str, Any]],
    predicted: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    category_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    normalized_mapping = {
        normalize_semantic_category(source): normalize_semantic_category(target)
        for source, target in (category_mapping or {}).items()
    }

    def category_fn(unit: dict[str, Any]) -> str:
        canonical = _category(unit)
        return normalized_mapping.get(canonical, canonical)

    exact = _match(gold, predicted, lambda g, p: 1.0 if _span(g) == _span(p) and _span(g) is not None else 0.0, 1.0)
    overlap = _match(gold, predicted, lambda g, p: 1.0 if span_iou(g, p) > 0 else 0.0, 1.0)
    iou = _match(gold, predicted, span_iou, iou_threshold)

    def category_accuracy(matches: list[tuple[int, int, float]]) -> float:
        return sum(category_fn(gold[gi]) == category_fn(predicted[pi]) for gi, pi, _ in matches) / len(matches) if matches else 0.0

    exact_joint = [(gi, pi, score) for gi, pi, score in exact if category_fn(gold[gi]) == category_fn(predicted[pi])]
    iou_joint = [(gi, pi, score) for gi, pi, score in iou if category_fn(gold[gi]) == category_fn(predicted[pi])]
    categories = sorted({category_fn(unit) for unit in gold + predicted})
    iou_by_gold = {gi: pi for gi, pi, _ in iou}
    per_category: list[dict[str, Any]] = []
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for gi, pi, _ in iou:
        confusion[category_fn(gold[gi])][category_fn(predicted[pi])] += 1
    for category_label in categories:
        gold_count = sum(category_fn(unit) == category_label for unit in gold)
        predicted_count = sum(category_fn(unit) == category_label for unit in predicted)
        exact_span_tp = sum(category_fn(gold[gi]) == category_label for gi, _, _ in exact)
        iou_span_tp = sum(category_fn(gold[gi]) == category_label for gi, _, _ in iou)
        category_tp = sum(category_fn(gold[gi]) == category_label and category_fn(predicted[pi]) == category_label for gi, pi, _ in iou)
        per_category.append({"category": category_label, "gold_count": gold_count, "predicted_count": predicted_count, "exact_span_tp": exact_span_tp, "iou_span_tp": iou_span_tp, "category_tp": category_tp, **_prf(category_tp, predicted_count, gold_count)})
    micro_tp = len(iou_joint)
    macro_precision = sum(item["precision"] for item in per_category) / len(per_category) if per_category else 0.0
    macro_recall = sum(item["recall"] for item in per_category) / len(per_category) if per_category else 0.0
    macro_f1 = sum(item["f1"] for item in per_category) / len(per_category) if per_category else 0.0
    gold_supported = [item for item in per_category if item["gold_count"] > 0]
    macro_gold_supported = {
        "precision": sum(item["precision"] for item in gold_supported) / len(gold_supported) if gold_supported else 0.0,
        "recall": sum(item["recall"] for item in gold_supported) / len(gold_supported) if gold_supported else 0.0,
        "f1": sum(item["f1"] for item in gold_supported) / len(gold_supported) if gold_supported else 0.0,
        "label_count": len(gold_supported),
        "label_universe": "gold_supported_categories",
    }

    def risk(unit: dict[str, Any]) -> float:
        if unit.get("privacy_risk") is not None:
            return float(unit["privacy_risk"])
        return float(estimate_privacy_risk(_category(unit), str(unit.get("raw_content", ""))))

    matched_gold = {gi for gi, _, _ in iou_joint}
    total_weight = sum(risk(unit) for unit in gold)
    privacy_weighted = sum(risk(gold[index]) for index in matched_gold) / total_weight if total_weight else 0.0

    def subset_metrics(predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        indices = {index for index, unit in enumerate(gold) if predicate(unit)}
        matched = len(indices & matched_gold)
        return {
            "support": len(indices),
            "matched": matched,
            "recall": matched / len(indices) if indices else None,
        }

    identity = subset_metrics(lambda unit: _category(unit) in IDENTITY_CATEGORIES)
    medical_sensitive = subset_metrics(lambda unit: _category(unit) in MEDICAL_SENSITIVE_CATEGORIES)
    task_critical = subset_metrics(
        lambda unit: unit.get("role") == "task_goal"
        or float(unit.get("task_dependency", 0.0) or 0.0) >= 0.5
    )

    return {
        "matching_algorithm": "stable_greedy_max_score_one_to_one",
        "iou_threshold": iou_threshold,
        "counts": {"gold": len(gold), "predicted": len(predicted)},
        "metric_semantics": {
            "category_micro": "IoU-matched span plus exact canonical category over all predictions/gold",
            "category_macro": "unweighted mean over the union of gold and predicted categories",
            "privacy_weighted_recall": "privacy-risk-weighted recall over IoU matches with exact canonical category",
            "zero_support_subset_recall": "null",
        },
        "category_mapping": {
            "applied": bool(normalized_mapping),
            "mapping": dict(sorted(normalized_mapping.items())),
            "scope": "evaluation_only",
        },
        "span": {
            "exact": _prf(len(exact), len(predicted), len(gold)),
            "overlap": _prf(len(overlap), len(predicted), len(gold)),
            "iou": _prf(len(iou), len(predicted), len(gold)),
        },
        "category": {
            "accuracy_given_exact_span": category_accuracy(exact),
            "accuracy_given_iou_match": category_accuracy(iou),
            "micro": _prf(micro_tp, len(predicted), len(gold)),
            "macro": {
                "precision": macro_precision,
                "recall": macro_recall,
                "f1": macro_f1,
                "label_count": len(per_category),
                "label_universe": "union_of_gold_and_predicted_categories",
            },
            "macro_gold_supported": macro_gold_supported,
        },
        "joint": {
            "exact_span_and_category": _prf(len(exact_joint), len(predicted), len(gold)),
            "iou_and_category": _prf(len(iou_joint), len(predicted), len(gold)),
        },
        "per_category": per_category,
        "confusion_matrix": {gold_category: dict(counts) for gold_category, counts in sorted(confusion.items())},
        "privacy_weighted_recall": privacy_weighted,
        "identity": identity,
        "medical_sensitive": medical_sensitive,
        "task_critical": task_critical,
        "identity_recall": identity["recall"],
        "medical_sensitive_recall": medical_sensitive["recall"],
        "task_critical_recall": task_critical["recall"],
    }
