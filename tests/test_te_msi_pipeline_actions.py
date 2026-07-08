"""Tests for TE-MSI pipeline action definitions."""

from __future__ import annotations

import unittest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.candidate_generator import ActionCandidateGenerator


class ActionEnumTests(unittest.TestCase):
    """Verify InformationAction enum has exactly the four expected values."""

    def test_action_values(self) -> None:
        """Ensure only local, abstract, obfuscate, retain exist."""
        values = {a.value for a in InformationAction}
        expected = {"local", "abstract", "obfuscate", "retain"}
        self.assertEqual(values, expected)

    def test_no_drop(self) -> None:
        """Drop must not be an action."""
        values = {a.value for a in InformationAction}
        self.assertNotIn("drop", values)

    def test_no_cloud(self) -> None:
        """Cloud must not be an action name in InformationAction."""
        values = {a.value for a in InformationAction}
        self.assertNotIn("cloud", values)

    def test_str_serialization(self) -> None:
        """Values serialize as plain strings via JSON."""
        import json

        action = InformationAction.RETAIN
        self.assertEqual(json.dumps(action.value), '"retain"')

    def test_len_four(self) -> None:
        """Exactly four actions."""
        self.assertEqual(len(InformationAction), 4)


class CandidateGeneratorTests(unittest.TestCase):
    """Verify ActionCandidateGenerator produces four candidates per unit."""

    def setUp(self) -> None:
        self.generator = ActionCandidateGenerator()
        self.unit = {
            "id": "I1",
            "raw_content": "John Smith",
            "semantic_category": "person_name",
            "privacy_risk": 0.95,
            "task_dependency": 0.01,
        }
        self.task = {"task_type": "medical_diagnosis"}

    def test_generates_four_candidates(self) -> None:
        candidates = self.generator.generate_for_unit(self.unit, self.task)
        self.assertEqual(len(candidates), 4)

    def test_candidate_actions(self) -> None:
        candidates = self.generator.generate_for_unit(self.unit, self.task)
        actions = {c.action for c in candidates}
        expected = {
            InformationAction.LOCAL,
            InformationAction.ABSTRACT,
            InformationAction.OBFUSCATE,
            InformationAction.RETAIN,
        }
        self.assertEqual(actions, expected)

    def test_local_not_visible(self) -> None:
        candidates = self.generator.generate_for_unit(self.unit, self.task)
        local = next(c for c in candidates if c.action == InformationAction.LOCAL)
        self.assertFalse(local.visible_to_cloud)
        self.assertIsNone(local.transformed_content)

    def test_retain_visible_with_raw_content(self) -> None:
        candidates = self.generator.generate_for_unit(self.unit, self.task)
        retain = next(c for c in candidates if c.action == InformationAction.RETAIN)
        self.assertTrue(retain.visible_to_cloud)
        self.assertEqual(retain.transformed_content, "John Smith")

    def test_abstract_visible_with_transformed(self) -> None:
        candidates = self.generator.generate_for_unit(self.unit, self.task)
        abstract = next(c for c in candidates if c.action == InformationAction.ABSTRACT)
        self.assertTrue(abstract.visible_to_cloud)
        self.assertIsNotNone(abstract.transformed_content)
        self.assertNotEqual(abstract.transformed_content, "John Smith")

    def test_obfuscate_visible_with_transformed(self) -> None:
        candidates = self.generator.generate_for_unit(self.unit, self.task)
        obfuscate = next(
            c for c in candidates if c.action == InformationAction.OBFUSCATE
        )
        self.assertTrue(obfuscate.visible_to_cloud)
        self.assertIsNotNone(obfuscate.transformed_content)

    def test_generate_dict(self) -> None:
        result = self.generator.generate([self.unit], self.task)
        self.assertIn("I1", result)
        self.assertEqual(len(result["I1"]), 4)


if __name__ == "__main__":
    unittest.main()
