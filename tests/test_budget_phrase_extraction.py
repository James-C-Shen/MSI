from __future__ import annotations

import unittest

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


class BudgetPhraseExtractionTests(unittest.TestCase):
    def parse_budget_texts(self, prompt: str) -> list[str]:
        units = RuleInformationParser().parse(
            prompt,
            Task("t1", "travel_planning", "help the user plan their trip"),
        )
        return [unit.text for unit in units if unit.category == "budget"]

    def test_budget_phrases_are_preserved(self) -> None:
        prompts = [
            "Budget is 2500.",
            "Budget is roughly £2500.",
            "My budget is £600.",
            "Full budget is £400.",
            "We can spend up to £2500.",
            "We can only spend £2000.",
            "under £800.",
            "within £600.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                budgets = self.parse_budget_texts(prompt)
                self.assertTrue(budgets)
                self.assertNotEqual(budgets[0].lower(), "budget")
                self.assertNotEqual(budgets[0].lower(), "free")
                self.assertRegex(budgets[0], r"\d")
                if not prompt.strip().startswith(("£", "$")):
                    self.assertGreater(len(budgets[0]), len("2500"))

    def test_free_is_not_budget(self) -> None:
        budgets = self.parse_budget_texts("I need a hotel with free WiFi and free parking.")
        self.assertEqual(budgets, [])


if __name__ == "__main__":
    unittest.main()
