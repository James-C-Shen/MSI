from __future__ import annotations

import unittest

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


def parse(prompt: str):
    return RuleInformationParser().parse(prompt, Task("t1", "travel_planning", "help plan"))


def text(unit) -> str:
    return str(getattr(unit, "text", getattr(unit, "raw_content", "")))


def category(unit) -> str:
    return str(getattr(unit, "category", getattr(unit, "semantic_category", "")))


def has_unit(units, cat: str, text_substr: str) -> bool:
    return any(category(unit) == cat and text_substr.lower() in text(unit).lower() for unit in units)


def not_has_unit(units, cat: str, text_substr: str) -> bool:
    return not has_unit(units, cat, text_substr)


class BudgetDateFalsePositiveTests(unittest.TestCase):
    def test_current_bug_around_iso_date_is_not_budget(self) -> None:
        prompt = (
            "Hi, my name is Rachel Okonkwo. I'm looking to book a trip from "
            "Manchester to Belfast around 2026-07-25 for 7 days. Budget is 2500. "
            "My youngest has a nut allergy."
        )
        units = parse(prompt)

        self.assertTrue(has_unit(units, "travel_date", "2026-07-25"))
        self.assertTrue(has_unit(units, "budget", "Budget is 2500"))
        self.assertTrue(not_has_unit(units, "budget", "around 2026"))
        self.assertTrue(not_has_unit(units, "budget", "2026-07-25"))

    def test_real_around_currency_budget_is_kept(self) -> None:
        prompt = "I'm planning a trip to Belfast around 2026-07-25 for 7 days. Around £2500 would be my budget."
        units = parse(prompt)

        self.assertTrue(has_unit(units, "travel_date", "2026-07-25"))
        self.assertTrue(has_unit(units, "budget", "Around £2500"))
        self.assertTrue(not_has_unit(units, "budget", "around 2026"))

    def test_about_date_is_not_budget(self) -> None:
        prompt = "Plan a trip to York about 2026-08-03 for 5 days. My budget is £600."
        units = parse(prompt)

        self.assertTrue(has_unit(units, "travel_date", "2026-08-03"))
        self.assertTrue(has_unit(units, "budget", "My budget is £600"))
        self.assertTrue(not_has_unit(units, "budget", "about 2026"))

    def test_budget_without_currency_with_context_is_kept(self) -> None:
        self.assertTrue(has_unit(parse("My budget is around 2500 for this trip."), "budget", "My budget is around 2500"))

    def test_spend_without_currency_with_context_is_kept(self) -> None:
        self.assertTrue(has_unit(parse("We can only spend 2000 for the whole holiday."), "budget", "We can only spend 2000"))

    def test_bare_around_duration_is_not_budget(self) -> None:
        units = parse("We will stay around 7 days in Belfast.")

        self.assertTrue(not_has_unit(units, "budget", "around 7"))
        self.assertTrue(has_unit(units, "trip_duration", "7 days"))

    def test_free_is_not_budget(self) -> None:
        units = parse("We need a hotel with free WiFi and free parking.")

        self.assertTrue(not_has_unit(units, "budget", "free"))
        self.assertTrue(has_unit(units, "feature", "free WiFi"))
        self.assertTrue(has_unit(units, "feature", "free parking"))


if __name__ == "__main__":
    unittest.main()
