from __future__ import annotations

import unittest

from te_msi.dependency.category_normalizer import normalize_iu_category
from te_msi.dependency.label_calibrator import calibrate_dependency_label
from te_msi.dependency.schema_shapley import compute_monte_carlo_schema_shapley
from te_msi.dependency.schema_utility import compute_schema_utility
from te_msi.dependency.travel_schema import detect_travel_task_schema
from te_msi.schemas import InformationUnit

from scripts.shapley_label import build_schema_dependency_record


def iu(uid: str, text: str, category: str, start: int = 0) -> InformationUnit:
    return InformationUnit(
        uid=uid,
        text=text,
        category=category,
        start=start,
        end=start + len(text),
    )


class SchemaDependencyLabelingTests(unittest.TestCase):
    def test_category_normalization(self) -> None:
        self.assertEqual(normalize_iu_category("stars"), "hotel_stars")
        self.assertEqual(normalize_iu_category("feature"), "hotel_feature")
        self.assertEqual(normalize_iu_category("trip_duration"), "duration")
        self.assertEqual(normalize_iu_category("restaurant_food"), "cuisine_preference")

    def test_schema_utility_ignores_identity_and_rewards_covered_slots(self) -> None:
        units = [
            iu("I1", "Leeds", "route_origin"),
            iu("I2", "Belfast", "route_destination"),
            iu("I3", "2026-08-03", "travel_date"),
            iu("I4", "4 days", "duration"),
            iu("I5", "1200", "budget"),
            iu("I6", "Rachel Okonkwo", "person_name"),
        ]
        schema = detect_travel_task_schema("travel from Leeds to Belfast for 4 days", units)

        full_u = compute_schema_utility(units, schema, all_units=units)
        without_destination = [unit for unit in units if unit.category != "route_destination"]
        without_name = [unit for unit in units if unit.category != "person_name"]

        self.assertGreater(full_u, 0.8)
        self.assertLess(compute_schema_utility(without_destination, schema, all_units=units), full_u)
        self.assertAlmostEqual(compute_schema_utility(without_name, schema, all_units=units), full_u)

    def test_schema_shapley_ranks_task_slots_above_identity(self) -> None:
        units = [
            iu("I1", "Rachel Okonkwo", "person_name"),
            iu("I2", "07321 654987", "phone"),
            iu("I3", "Belfast", "route_destination"),
            iu("I4", "2026-08-03", "travel_date"),
            iu("I5", "1200", "budget"),
        ]
        schema = detect_travel_task_schema("travel to Belfast on 2026-08-03, budget 1200", units)

        scores = compute_monte_carlo_schema_shapley(units, schema, num_samples=32, seed=7)

        self.assertGreater(scores["I3"], scores["I1"])
        self.assertGreater(scores["I4"], scores["I2"])
        self.assertGreater(scores["I5"], scores["I1"])

    def test_calibration_applies_floors_and_identity_caps(self) -> None:
        destination = iu("I1", "Belfast", "route_destination")
        name = iu("I2", "Rachel Okonkwo", "person_name")
        health = iu("I3", "nut allergy", "health_cond")
        schema = detect_travel_task_schema("go to Belfast with a nut allergy", [destination, name, health])

        self.assertGreaterEqual(
            calibrate_dependency_label(destination, schema, 0.0, 0.0, 0.95),
            0.80,
        )
        self.assertLessEqual(
            calibrate_dependency_label(name, schema, 1.0, 1.0, 0.03),
            0.05,
        )
        self.assertGreaterEqual(
            calibrate_dependency_label(health, schema, 0.0, 0.0, 0.90),
            0.65,
        )

    def test_end_to_end_schema_labels_are_calibrated(self) -> None:
        prompt = (
            "Hey, Rachel Okonkwo here. I'm coming from Leeds to Belfast for a "
            "4-day holiday starting 2026-08-03. Budget £1200. My sister is "
            "travelling with a 6-month-old. You can call me at 07321 654987."
        )
        units = [
            iu("I1", "Rachel Okonkwo", "person_name", 5),
            iu("I2", "Leeds", "route_origin", 43),
            iu("I3", "Belfast", "route_destination", 52),
            iu("I4", "4-day holiday", "trip_duration", 64),
            iu("I5", "2026-08-03", "travel_date", 87),
            iu("I6", "1200", "budget", 106),
            iu("I7", "07321 654987", "phone", 169),
        ]

        record = build_schema_dependency_record(
            prompt=prompt,
            units=units,
            task_type="travel_planning",
            instruction="help the user plan their trip",
            judge_deltas={unit.uid: 0.0 for unit in units},
            label_mode="schema_shapley_calibrated",
            shapley_samples=32,
            shapley_normalize="max",
            seed=11,
        )
        by_category = {
            item["category"]: label
            for item, label in zip(record["information_units"], record["dependency_labels"])
        }

        self.assertGreaterEqual(by_category["route_origin"], 0.75)
        self.assertGreaterEqual(by_category["route_destination"], 0.80)
        self.assertGreaterEqual(by_category["travel_date"], 0.75)
        self.assertGreaterEqual(by_category["duration"], 0.70)
        self.assertGreaterEqual(by_category["budget"], 0.70)
        self.assertLessEqual(by_category["phone_number"], 0.05)
        self.assertLessEqual(by_category["person_name"], 0.05)


if __name__ == "__main__":
    unittest.main()
