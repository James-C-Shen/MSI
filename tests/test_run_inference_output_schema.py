from __future__ import annotations

import unittest

from scripts.run_inference import serialize_inference_unit, set_dependency_score
from te_msi.schemas import InformationUnit


class RunInferenceOutputSchemaTests(unittest.TestCase):
    def test_set_dependency_score_updates_object_fields(self) -> None:
        unit = InformationUnit("I1", "Belfast", "route_destination")

        set_dependency_score(unit, 0.8297)

        self.assertAlmostEqual(unit.task_dependency, 0.8297)
        self.assertAlmostEqual(unit.dependency, 0.8297)

    def test_set_dependency_score_updates_dict_fields(self) -> None:
        unit = {"task_dependency": 0.0}

        set_dependency_score(unit, 0.42)

        self.assertEqual(unit["task_dependency"], 0.42)
        self.assertEqual(unit["dependency"], 0.42)

    def test_serialized_unit_contains_required_fields(self) -> None:
        unit = InformationUnit("I1", "nut allergy", "health_cond", start=10, end=21)
        set_dependency_score(unit, 0.69)

        payload = serialize_inference_unit(unit, attention=0.2)

        for key in (
            "id",
            "raw_content",
            "span",
            "semantic_category",
            "privacy_risk",
            "task_dependency",
            "dependency",
            "attention",
        ):
            self.assertIn(key, payload)
        self.assertAlmostEqual(payload["task_dependency"], payload["dependency"])
        self.assertGreaterEqual(payload["privacy_risk"], 0.85)

    def test_expected_travel_categories_can_be_serialized(self) -> None:
        units = [
            InformationUnit("I1", "Rachel Okonkwo", "person_name"),
            InformationUnit("I2", "book a trip", "task_goal"),
            InformationUnit("I3", "Manchester", "route_origin"),
            InformationUnit("I4", "Belfast", "route_destination"),
            InformationUnit("I5", "2026-07-25", "travel_date"),
            InformationUnit("I6", "7 days", "duration"),
            InformationUnit("I7", "2500", "budget"),
            InformationUnit("I8", "nut allergy", "health_cond"),
        ]
        categories = set()
        for idx, unit in enumerate(units):
            set_dependency_score(unit, idx / 10)
            categories.add(serialize_inference_unit(unit, attention=0.1)["semantic_category"])

        self.assertEqual(
            categories,
            {
                "person_name",
                "task_goal",
                "route_origin",
                "route_destination",
                "travel_date",
                "duration",
                "budget",
                "health_cond",
            },
        )


if __name__ == "__main__":
    unittest.main()
