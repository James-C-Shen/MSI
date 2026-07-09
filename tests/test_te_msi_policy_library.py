"""Tests for rule-based TE-MSI policy library."""

from __future__ import annotations

import unittest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.policy_library import (
    AbstractClinicalPolicy,
    AllRetainPolicy,
    PrivacyFirstPolicy,
    UtilityFirstPolicy,
    build_policy_from_rule,
)


def _unit(uid: str, category: str, dependency: float, risk: float = 0.5, raw: str | None = None) -> dict:
    return {
        "id": uid,
        "raw_content": raw or f"raw_{category}",
        "semantic_category": category,
        "privacy_risk": risk,
        "task_dependency": dependency,
    }


class PolicyLibraryTests(unittest.TestCase):
    def test_all_retain_policy(self) -> None:
        policy = AllRetainPolicy()
        units = [_unit("I1", "person_name", 0.01, raw="John Smith"), _unit("I2", "age", 0.45), _unit("I3", "symptom", 0.75)]
        self.assertEqual([policy.select_action(unit, {}) for unit in units], ["retain", "retain", "retain"])

    def test_privacy_first_policy(self) -> None:
        policy = PrivacyFirstPolicy()
        task = {"task_type": "medical_diagnosis"}
        self.assertEqual(policy.select_action(_unit("I1", "person_name", 0.01), task), "local")
        self.assertEqual(policy.select_action(_unit("I2", "age", 0.45), task), "obfuscate")
        self.assertEqual(policy.select_action(_unit("I3", "symptom", 0.75), task), "abstract")
        self.assertEqual(policy.select_action(_unit("I4", "task_goal", 0.8), task), "retain")
        self.assertEqual(policy.select_action(_unit("I5", "negated_medical_history", 0.5), task), "obfuscate")

    def test_utility_first_policy(self) -> None:
        policy = UtilityFirstPolicy()
        self.assertEqual(policy.select_action(_unit("I1", "person_name", 0.01), {}), "local")
        self.assertEqual(policy.select_action(_unit("I2", "age", 0.45), {}), "retain")
        self.assertEqual(policy.select_action(_unit("I3", "symptom", 0.75), {}), "retain")
        self.assertEqual(policy.select_action(_unit("I4", "gender", 0.2), {}), "local")

    def test_abstract_clinical_policy(self) -> None:
        policy = AbstractClinicalPolicy()
        self.assertEqual(policy.select_action(_unit("I1", "person_name", 0.01), {}), "local")
        self.assertEqual(policy.select_action(_unit("I2", "age", 0.45), {}), "obfuscate")
        self.assertEqual(policy.select_action(_unit("I3", "gender", 0.2), {}), "obfuscate")
        self.assertEqual(policy.select_action(_unit("I4", "symptom", 0.75), {}), "abstract")
        self.assertEqual(policy.select_action(_unit("I5", "lab_result", 0.8), {}), "obfuscate")
        self.assertEqual(policy.select_action(_unit("I6", "task_goal", 0.8), {}), "retain")

    def test_build_policy_from_rule_uses_candidate_transform_metadata(self) -> None:
        units = [_unit("I2", "age", 0.45, raw="65-year-old")]
        task = {"task_type": "medical_diagnosis"}
        candidates = ActionCandidateGenerator().generate(units, task)

        allocation = build_policy_from_rule(PrivacyFirstPolicy(), task, units, candidates)

        allocated = allocation.allocated_units[0]
        self.assertEqual(allocated.action, InformationAction.OBFUSCATE)
        self.assertEqual(allocated.transformed_content, "older adult")
        self.assertIn("transform", allocated.metadata)
        self.assertEqual(allocated.metadata["transform"]["strategy"], "age_bucket")
        self.assertEqual(allocated.metadata["rule_policy_name"], "privacy_first")


if __name__ == "__main__":
    unittest.main()
