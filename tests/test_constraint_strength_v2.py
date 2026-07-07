from __future__ import annotations

import unittest

from te_msi.dependency.constraint_strength import estimate_constraint_strength
from te_msi.dependency.label_calibrator import explain_dependency_label
from te_msi.dependency.travel_schema import detect_travel_task_schema
from te_msi.schemas import InformationUnit


def unit(text: str, category: str) -> InformationUnit:
    return InformationUnit(uid=text, text=text, category=category, start=0, end=len(text))


class ConstraintStrengthV2Tests(unittest.TestCase):
    def label(self, prompt: str, text: str, category: str) -> float:
        iu = unit(text, category)
        schema = detect_travel_task_schema(prompt, [iu])
        return explain_dependency_label(
            iu,
            schema,
            schema_score=0.2,
            judge_delta=0.0,
            category_prior=0.65,
            prompt=prompt,
            all_units=[iu],
        ).final_label

    def test_must_wifi_scores_above_preferably_wifi(self) -> None:
        self.assertGreater(
            self.label("good WiFi is a must", "good WiFi", "hotel_feature"),
            self.label("preferably WiFi", "WiFi", "hotel_feature"),
        )

    def test_if_possible_parking_scores_below_need_parking(self) -> None:
        self.assertLess(
            self.label("secure parking if possible", "secure parking", "hotel_feature"),
            self.label("we need parking", "parking", "hotel_feature"),
        )

    def test_strong_attraction_scores_above_weak_attraction(self) -> None:
        self.assertGreater(
            self.label("really want to visit Roman Baths", "Roman Baths", "attraction_preference"),
            self.label("is art gallery worth visiting?", "art gallery", "attraction_preference"),
        )

    def test_health_hard_signal_remains_high(self) -> None:
        self.assertGreaterEqual(self.label("My youngest has a nut allergy", "nut allergy", "health_cond"), 0.65)

    def test_identity_is_not_boosted_by_strength(self) -> None:
        iu = unit("Rachel Okonkwo", "person_name")
        schema = detect_travel_task_schema("Rachel Okonkwo must travel", [iu])
        label = explain_dependency_label(iu, schema, 1.0, 1.0, 0.03, prompt="Rachel Okonkwo must travel", all_units=[iu]).final_label
        self.assertLessEqual(label, 0.05)

    def test_strength_classifier(self) -> None:
        self.assertGreater(estimate_constraint_strength("WiFi is a must", "hotel_feature"), 1.0)
        self.assertLess(estimate_constraint_strength("if possible parking", "hotel_feature"), 1.0)


if __name__ == "__main__":
    unittest.main()
