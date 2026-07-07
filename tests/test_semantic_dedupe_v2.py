from __future__ import annotations

import unittest

from te_msi.dependency.semantic_dedupe import semantic_dedupe_units
from te_msi.dependency.travel_schema import detect_travel_task_schema
from te_msi.schemas import InformationUnit


def iu(uid: str, text: str, category: str, start: int) -> InformationUnit:
    return InformationUnit(uid=uid, text=text, category=category, start=start, end=start + len(text))


class SemanticDedupeV2Tests(unittest.TestCase):
    def dedupe(self, units: list[InformationUnit]) -> list[InformationUnit]:
        schema = detect_travel_task_schema("travel prompt", units)
        return semantic_dedupe_units(units, schema=schema, prompt="travel prompt")

    def test_companions_keeps_longer_containing_phrase(self) -> None:
        result = self.dedupe([
            iu("I1", "my sister and her baby", "companions", 0),
            iu("I2", "my sister", "companions", 3),
        ])
        self.assertEqual([unit.text for unit in result], ["my sister and her baby"])

    def test_duplicate_companions_keeps_one(self) -> None:
        result = self.dedupe([
            iu("I1", "my girlfriend", "companions", 0),
            iu("I2", "my girlfriend", "companions", 30),
        ])
        self.assertEqual(len(result), 1)

    def test_wifi_free_wifi_keeps_more_specific(self) -> None:
        result = self.dedupe([
            iu("I1", "WiFi", "hotel_feature", 0),
            iu("I2", "free WiFi", "hotel_feature", 10),
        ])
        self.assertEqual([unit.text for unit in result], ["free WiFi"])

    def test_distinct_hotel_features_are_preserved(self) -> None:
        result = self.dedupe([
            iu("I1", "free WiFi", "hotel_feature", 0),
            iu("I2", "secure parking", "hotel_feature", 20),
        ])
        self.assertEqual({unit.text for unit in result}, {"free WiFi", "secure parking"})

    def test_health_keeps_more_specific_phrase(self) -> None:
        result = self.dedupe([
            iu("I1", "pregnant", "health_cond", 0),
            iu("I2", "6 months pregnant", "health_cond", 5),
        ])
        self.assertEqual([unit.text for unit in result], ["6 months pregnant"])

    def test_health_and_accessibility_are_preserved(self) -> None:
        result = self.dedupe([
            iu("I1", "walks with a stick", "health_cond", 0),
            iu("I2", "accessible rooms", "accessibility_need", 30),
        ])
        self.assertEqual({unit.text for unit in result}, {"walks with a stick", "accessible rooms"})


if __name__ == "__main__":
    unittest.main()
