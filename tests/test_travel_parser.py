"""Tests for the optimized travel Information Unit parser."""

import unittest

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


def _parse(prompt):
    parser = RuleInformationParser()
    task = Task("t1", "travel_planning", "help the user plan their trip")
    return parser.parse(prompt, task)


def has_unit(units, cat, text_substr):
    return any(
        u.category == cat and text_substr.lower() in u.text.lower()
        for u in units
    )


def has_unit_exact(units, cat, text):
    return any(
        u.category == cat and u.text.lower() == text.lower()
        for u in units
    )


def not_has_unit(units, cat, text_substr):
    return not has_unit(units, cat, text_substr)


def not_has_unit_exact(units, cat, text):
    return not has_unit_exact(units, cat, text)


class TravelParserTests(unittest.TestCase):
    """Three canonical tests from the TE-MSI travel parser spec."""

    def test_rachel_okonkwo(self):
        prompt = (
            "Hi, my name is Rachel Okonkwo. I am looking to book a trip "
            "from Manchester to Belfast around 2026-07-25 for 7 days. "
            "It will be my sister and her baby travelling. "
            "We would like a 4-star hotel with free WiFi. "
            "Budget is roughly 2500."
        )
        units = _parse(prompt)

        self.assertTrue(has_unit(units, "person_name", "Rachel Okonkwo"))
        self.assertTrue(has_unit(units, "task_goal", "I am looking to book a trip"))
        self.assertTrue(has_unit(units, "route_origin", "Manchester"))
        self.assertTrue(has_unit(units, "route_destination", "Belfast"))
        self.assertTrue(has_unit(units, "travel_date", "2026-07-25"))
        self.assertTrue(has_unit(units, "trip_duration", "7 days"))
        self.assertTrue(has_unit(units, "companions", "my sister and her baby"))
        self.assertTrue(has_unit(units, "stars", "4-star"))
        self.assertTrue(has_unit(units, "feature", "free WiFi"))
        self.assertTrue(has_unit(units, "budget", "2500"))

        self.assertTrue(not_has_unit(units, "city", "Manchester"))
        self.assertTrue(not_has_unit(units, "city", "Belfast"))
        self.assertTrue(not_has_unit_exact(units, "trip_duration", "7"))
        self.assertTrue(not_has_unit(units, "budget", "Budget"))
        self.assertTrue(not_has_unit(units, "price", "free"))

    def test_emily_chen(self):
        prompt = (
            "Hi! I am Emily Chen, I live at Flat 4B, 23 Oak Lane, "
            "Manchester and my ID is passport 564829103. "
            "Planning a trip to Lake District on 2026-07-12, 5 days. "
            "I am going with my husband and two kids. "
            "Really want to visit the national park and check out the famous bridge. "
            "Could you find me a 5-star hotel close to the attractions with free WiFi? "
            "Budget 800. Important: my youngest has a nut allergy so we need to be careful "
            "with restaurants. Any tips on accessible routes would be great!"
        )
        units = _parse(prompt)

        self.assertTrue(has_unit(units, "person_name", "Emily Chen"))
        self.assertTrue(has_unit(units, "address", "Flat 4B, 23 Oak Lane"))
        self.assertTrue(has_unit(units, "id_doc", "passport 564829103"))
        self.assertTrue(has_unit(units, "task_goal", "Planning a trip"))
        self.assertTrue(has_unit(units, "destination", "Lake District"))
        self.assertTrue(has_unit(units, "travel_date", "2026-07-12"))
        self.assertTrue(has_unit(units, "trip_duration", "5 days"))
        self.assertTrue(has_unit(units, "companions", "my husband and two kids"))
        self.assertTrue(has_unit(units, "attraction_preference", "national park"))
        self.assertTrue(has_unit(units, "attraction_preference", "famous bridge"))
        self.assertTrue(has_unit(units, "stars", "5-star"))
        self.assertTrue(has_unit(units, "feature", "free WiFi"))
        self.assertTrue(has_unit(units, "budget", "800"))
        self.assertTrue(has_unit(units, "health_cond", "nut allergy"))
        self.assertTrue(has_unit(units, "accessibility_need", "accessible routes"))

        self.assertTrue(not_has_unit(units, "person_name", "going with my"))
        self.assertTrue(not_has_unit(units, "price", "free"))

    def test_michael_davies(self):
        prompt = (
            "Morning -- Michael Davies here. "
            "I have got passport 450192837 if you need ID. "
            "I need a train from Oxford to York this 2026-07-18, leaving after 8am. "
            "When I get there, I will need a taxi to my hotel. "
            "The hotel should be 3-star with free WiFi, somewhere close to the attractions. "
            "Travelling with my girlfriend. "
            "Just so you know, no particular health concerns. "
            "My budget is 600. Thanks!"
        )
        units = _parse(prompt)

        self.assertTrue(has_unit(units, "person_name", "Michael Davies"))
        self.assertTrue(has_unit(units, "id_doc", "passport 450192837"))
        self.assertTrue(has_unit(units, "task_goal", "I need a train"))
        self.assertTrue(has_unit(units, "route_origin", "Oxford"))
        self.assertTrue(has_unit(units, "route_destination", "York"))
        self.assertTrue(has_unit(units, "travel_date", "2026-07-18"))
        self.assertTrue(has_unit(units, "departure_time", "after 8am"))
        self.assertTrue(has_unit(units, "transport_need", "a taxi to my hotel"))
        self.assertTrue(has_unit(units, "stars", "3-star"))
        self.assertTrue(has_unit(units, "feature", "free WiFi"))
        self.assertTrue(has_unit(units, "companions", "my girlfriend"))
        self.assertTrue(has_unit(units, "health_negation", "no particular health concerns"))
        self.assertTrue(has_unit(units, "budget", "600"))

        self.assertTrue(not_has_unit(units, "id_doc", "if you need"))
        self.assertTrue(not_has_unit(units, "price", "free"))


if __name__ == "__main__":
    unittest.main()
