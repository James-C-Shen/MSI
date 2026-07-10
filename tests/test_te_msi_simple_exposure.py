"""Tests for simple action-weighted exposure metric."""

from __future__ import annotations

import unittest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy
from te_msi.allocation.simple_exposure import compute_simple_exposure


def _policy(name: str, units: list[AllocatedInformationUnit]) -> AllocationPolicy:
    return AllocationPolicy(name=name, allocated_units=units)


def _allocated(
    uid: str,
    action: InformationAction,
    risk: float = 0.8,
    dep: float = 0.5,
    raw: str = "raw",
    transformed: str | None = None,
) -> AllocatedInformationUnit:
    return AllocatedInformationUnit(
        unit_id=uid,
        raw_content=raw,
        semantic_category="symptom",
        privacy_risk=risk,
        task_dependency=dep,
        action=action,
        transformed_content=transformed,
        visible_to_cloud=action != InformationAction.LOCAL,
    )


class SimpleExposureTests(unittest.TestCase):
    def test_result_contains_comparison_metric_schema(self) -> None:
        result = compute_simple_exposure(_policy("retain", [_allocated("I1", InformationAction.RETAIN)]))
        self.assertTrue(
            {
                "estimator",
                "total_exposure",
                "direct_sensitive_exposure",
                "avoidable_exposure",
                "raw_score",
                "risk_mass",
                "unit_exposures",
            }.issubset(result)
        )
        self.assertEqual(result["estimator"], "simple_action_weighted_v0")

    def test_local_exposure_is_zero(self) -> None:
        result = compute_simple_exposure(_policy("local_only", [_allocated("I1", InformationAction.LOCAL)]))
        self.assertEqual(result["total_exposure"], 0.0)
        self.assertEqual(result["direct_sensitive_exposure"], 0.0)
        self.assertEqual(result["unit_exposures"][0]["effective_action_weight"], 0.0)

    def test_all_retain_exposure_higher_than_privacy_first(self) -> None:
        all_retain = compute_simple_exposure(
            _policy("all_retain", [_allocated("I1", InformationAction.RETAIN), _allocated("I2", InformationAction.RETAIN)])
        )
        privacy_first = compute_simple_exposure(
            _policy("privacy_first", [_allocated("I1", InformationAction.LOCAL), _allocated("I2", InformationAction.ABSTRACT, transformed="a symptom")])
        )
        self.assertGreater(all_retain["total_exposure"], privacy_first["total_exposure"])

    def test_obfuscate_same_as_raw_gets_effective_weight_one(self) -> None:
        result = compute_simple_exposure(
            _policy(
                "negated",
                [
                    _allocated(
                        "I1",
                        InformationAction.OBFUSCATE,
                        raw="no history of pneumonia",
                        transformed="no history of pneumonia",
                    )
                ],
            )
        )
        unit = result["unit_exposures"][0]
        self.assertEqual(unit["effective_action_weight"], 1.0)
        self.assertEqual(unit["weight_adjustment_reason"], "transformed_content_matches_raw_content")

    def test_obfuscation_weight_is_lower_than_retain_when_content_changes(self) -> None:
        result = compute_simple_exposure(
            _policy(
                "age",
                [
                    _allocated(
                        "I1",
                        InformationAction.OBFUSCATE,
                        raw="65-year-old",
                        transformed="older adult",
                    ),
                    _allocated("I2", InformationAction.RETAIN, raw="cough", transformed="cough"),
                ],
            )
        )
        by_id = {unit["unit_id"]: unit for unit in result["unit_exposures"]}
        self.assertLess(by_id["I1"]["effective_action_weight"], by_id["I2"]["effective_action_weight"])
        self.assertEqual(by_id["I2"]["effective_action_weight"], 1.0)

    def test_total_exposure_in_unit_interval(self) -> None:
        result = compute_simple_exposure(
            _policy("mixed", [_allocated("I1", InformationAction.RETAIN), _allocated("I2", InformationAction.OBFUSCATE, transformed="masked")])
        )
        self.assertGreaterEqual(result["total_exposure"], 0.0)
        self.assertLessEqual(result["total_exposure"], 1.0)


if __name__ == "__main__":
    unittest.main()
