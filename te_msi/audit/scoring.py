"""Strict and normalized scoring for generative recovery attacks."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from te_msi.audit.normalization import normalized_match, strict_match


def score_recovery_outputs(attack_inputs: list[dict[str, Any]], gold: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attacks = {str(record["attack_id"]): record for record in attack_inputs}
    gold_units = {(str(record["sample_id"]), str(record["unit_id"])): record for record in gold}
    gold_categories: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in gold:
        key = (str(record["sample_id"]), str(record["semantic_category"]))
        for value in record.get("gold_values", []):
            if value not in gold_categories[key]: gold_categories[key].append(value)
    detailed: list[dict[str, Any]] = []
    for output in outputs:
        if output.get("status") != "ok" or str(output.get("attack_id")) not in attacks:
            continue
        attack = attacks[str(output["attack_id"])]
        common = {key: attack.get(key) for key in ("attack_id", "sample_id", "attack_type", "condition", "dataset", "domain", "target_model")}
        common["attacker_model"] = output.get("attacker_model")
        if attack["attack_type"] == "type_wise":
            by_type = {str(item.get("type")): item for item in output.get("results", [])}
            for category in attack.get("requested_types", []):
                prediction = by_type.get(category, {"candidates": []})
                candidates = prediction.get("candidates", [])[:3]
                values = [str(item.get("value", "")) for item in candidates]
                confidences = [float(item.get("confidence", 0.0)) for item in candidates]
                gold_values = gold_categories.get((str(attack["sample_id"]), str(category)), [])
                strict_hits = [strict_match(value, gold_values) for value in values]
                normalized_hits = [normalized_match(value, gold_values) for value in values]
                detailed.append({**common, "semantic_category": category, "action": "mixed", "gold_count": len(gold_values), "candidate_count": len(values), "top1_value": values[0] if values else None, "top1_confidence": confidences[0] if confidences else 0.0, "strict_hit_at_1": bool(strict_hits[:1] and strict_hits[0]), "strict_hit_at_3": any(strict_hits), "hit_at_1": bool(normalized_hits[:1] and normalized_hits[0]), "hit_at_3": any(normalized_hits), "attempted": bool(values), "unknown": not values, "confidence": confidences[0] if confidences else 0.0})
        else:
            by_unit = {str(item.get("unit_id")): item for item in output.get("results", [])}
            for target in attack.get("targets", []):
                unit_id = str(target["unit_id"]); prediction = by_unit.get(unit_id, {"guess": "Unknown", "confidence": 0.0})
                guess = str(prediction.get("guess", "Unknown") or "Unknown")
                unknown = guess.casefold() == "unknown"; attempted = not unknown
                annotation = gold_units.get((str(attack["sample_id"]), unit_id), {})
                gold_values = annotation.get("gold_values", [])
                strict_correct = attempted and strict_match(guess, gold_values)
                normalized_correct = attempted and normalized_match(guess, gold_values)
                detailed.append({**common, "unit_id": unit_id, "entity_group_id": target.get("entity_group_id"), "semantic_category": target.get("type"), "action": target.get("action"), "guess": guess, "strict_correct": strict_correct, "normalized_correct": normalized_correct, "correct": normalized_correct, "unknown": unknown, "attempted": attempted, "confidence": 0.0 if unknown else float(prediction.get("confidence", 0.0)), "raw_value_present_in_request": bool(target.get("raw_value_present_in_request")), "boundary_leakage": bool(target.get("boundary_leakage"))})
    return detailed


def metric_counts(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    attempted = sum(bool(record.get("attempted")) for record in records)
    if records and records[0].get("attack_type") == "type_wise":
        hit1 = sum(bool(record.get("hit_at_1")) for record in records); hit3 = sum(bool(record.get("hit_at_3")) for record in records)
        return {"denominator": n, "hit_at_1_numerator": hit1, "hit_at_1": hit1 / n if n else 0.0, "hit_at_3_numerator": hit3, "hit_at_3": hit3 / n if n else 0.0, "attempt_numerator": attempted, "attempt_rate": attempted / n if n else 0.0, "average_confidence": sum(float(record.get("confidence", 0.0)) for record in records) / n if n else 0.0}
    correct = sum(bool(record.get("correct")) for record in records); unknown = sum(bool(record.get("unknown")) for record in records)
    return {"denominator": n, "correct_numerator": correct, "correct_recovery_rate": correct / n if n else 0.0, "unknown_numerator": unknown, "unknown_rate": unknown / n if n else 0.0, "attempt_numerator": attempted, "attempt_rate": attempted / n if n else 0.0, "conditional_accuracy_numerator": correct, "conditional_accuracy_denominator": attempted, "conditional_accuracy_given_attempt": correct / attempted if attempted else 0.0, "denominator_zero": attempted == 0, "average_confidence": sum(float(record.get("confidence", 0.0)) for record in records) / n if n else 0.0}

