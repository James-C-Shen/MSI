from __future__ import annotations

import unittest

from te_msi.dependency.slot_aligner import align_iu_to_slots
from te_msi.dependency.travel_schema import detect_travel_task_schema
from te_msi.schemas import InformationUnit


def city(text: str, prompt: str) -> InformationUnit:
    start = prompt.index(text)
    return InformationUnit(uid=text, text=text, category="city", start=start, end=start + len(text))


class CityContextualAlignmentV2Tests(unittest.TestCase):
    def assertCitySlot(self, prompt: str, name: str, expected: str) -> None:
        unit = city(name, prompt)
        schema = detect_travel_task_schema(prompt, [unit])
        self.assertIn(expected, align_iu_to_slots(unit, schema, prompt=prompt, all_units=[unit]))

    def test_hotel_in_city_aligns_destination(self) -> None:
        self.assertCitySlot(
            "I need a 4-star hotel in Bristol from 2026-12-15 for 5 nights.",
            "Bristol",
            "destination",
        )

    def test_departing_spending_pattern(self) -> None:
        prompt = "Departing Manchester on 2026-10-18, spending 5 days in Brighton."
        self.assertCitySlot(prompt, "Manchester", "route_origin")
        self.assertCitySlot(prompt, "Brighton", "destination")

    def test_from_to_pattern(self) -> None:
        prompt = "We fly from London to Bristol on 2026-11-18."
        self.assertCitySlot(prompt, "London", "route_origin")
        self.assertCitySlot(prompt, "Bristol", "route_destination")

    def test_day_trip_destination(self) -> None:
        self.assertCitySlot(
            "Also planning a day trip to Brighton if there's time.",
            "Brighton",
            "day_trip_destination",
        )

    def test_address_city_does_not_override_route(self) -> None:
        prompt = "you can reach me at 67 High Street, Oxford. We fly from London to Bristol."
        units = [city("Oxford", prompt), city("London", prompt), city("Bristol", prompt)]
        schema = detect_travel_task_schema(prompt, units)

        self.assertIn("address_city", align_iu_to_slots(units[0], schema, prompt=prompt, all_units=units))
        self.assertIn("route_origin", align_iu_to_slots(units[1], schema, prompt=prompt, all_units=units))
        self.assertIn("route_destination", align_iu_to_slots(units[2], schema, prompt=prompt, all_units=units))


if __name__ == "__main__":
    unittest.main()
