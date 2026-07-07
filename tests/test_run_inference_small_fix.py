from __future__ import annotations

import unittest

from scripts.run_inference import (
    normalize_information_units,
    serialize_inference_unit,
    set_dependency_score,
)
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


class RunInferenceSmallFixTests(unittest.TestCase):
    def test_serialized_inference_units_are_complete_and_normalized(self) -> None:
        prompt = (
            "Hi, my name is Rachel Okonkwo. I'm looking to book a trip from "
            "Manchester to Belfast around 2026-07-25 for 7 days. Budget is 2500. "
            "My youngest has a nut allergy."
        )
        units = RuleInformationParser().parse(
            prompt,
            Task("t1", "travel_planning", "help the user plan their trip"),
        )
        normalize_information_units(units)

        payloads = []
        for unit in units:
            score = 0.12 if unit.category == "person_name" else 0.7
            set_dependency_score(unit, score)
            payloads.append(serialize_inference_unit(unit, attention=0.1, prompt=prompt, task_type="travel_planning"))

        by_category = {payload["semantic_category"]: payload for payload in payloads}
        for payload in payloads:
            for key in ("semantic_category", "privacy_risk", "task_dependency", "dependency", "attention"):
                self.assertIn(key, payload)
            self.assertAlmostEqual(payload["task_dependency"], payload["dependency"])

        self.assertLessEqual(by_category["person_name"]["dependency"], 0.05)
        self.assertGreaterEqual(by_category["person_name"]["privacy_risk"], 0.9)
        self.assertIn("duration", by_category)
        self.assertNotIn("trip_duration", by_category)
        self.assertEqual(by_category["budget"]["semantic_category"], "budget")
        self.assertGreaterEqual(by_category["health_cond"]["privacy_risk"], 0.85)


if __name__ == "__main__":
    unittest.main()
