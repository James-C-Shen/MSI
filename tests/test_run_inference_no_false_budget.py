from __future__ import annotations

import unittest

from scripts.run_inference import normalize_information_units, serialize_inference_unit, set_dependency_score
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


class RunInferenceNoFalseBudgetTests(unittest.TestCase):
    def test_bug_prompt_has_no_around_2026_budget_in_serialized_output(self) -> None:
        prompt = (
            "Hi, my name is Rachel Okonkwo. I'm looking to book a trip from "
            "Manchester to Belfast around 2026-07-25 for 7 days. Budget is 2500. "
            "My youngest has a nut allergy."
        )
        units = RuleInformationParser().parse(prompt, Task("t1", "travel_planning", "help plan"))
        normalize_information_units(units)

        payloads = []
        for unit in units:
            set_dependency_score(unit, 0.5)
            payloads.append(serialize_inference_unit(unit, attention=0.1, prompt=prompt, task_type="travel_planning"))

        budgets = [item["raw_content"] for item in payloads if item["semantic_category"] == "budget"]
        categories = {item["semantic_category"] for item in payloads}

        self.assertIn("travel_date", categories)
        self.assertIn("duration", categories)
        self.assertEqual(budgets, ["Budget is 2500"])
        self.assertNotIn("around 2026", " ".join(budgets).lower())


if __name__ == "__main__":
    unittest.main()
