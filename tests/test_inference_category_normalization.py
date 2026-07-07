from __future__ import annotations

import unittest

from scripts.run_inference import normalize_information_units
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


class InferenceCategoryNormalizationTests(unittest.TestCase):
    def test_travel_categories_are_normalized_for_inference(self) -> None:
        prompt = (
            "Hi, my name is Rachel Okonkwo. I'm looking to book a trip from "
            "Manchester to Belfast around 2026-07-25 for 7 days. Budget is 2500."
        )
        units = RuleInformationParser().parse(
            prompt,
            Task("t1", "travel_planning", "help the user plan their trip"),
        )

        normalize_information_units(units)
        categories = {unit.category for unit in units}
        by_category = {unit.category: unit for unit in units}

        self.assertIn("duration", categories)
        self.assertNotIn("trip_duration", categories)
        self.assertIn("7 days", by_category["duration"].text)
        self.assertIn("budget", categories)
        self.assertIn("2500", by_category["budget"].text)


if __name__ == "__main__":
    unittest.main()
