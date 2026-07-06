import unittest

from scripts.shapley_label import (
    category_prior,
    combine_slot_delta_with_prior,
    compute_slot_delta,
    parse_slot_scores,
)
from te_msi.schemas import InformationUnit


class ShapleyLabelTests(unittest.TestCase):
    def test_identifier_categories_have_low_dependency_prior(self):
        self.assertLess(category_prior("person_name"), 0.1)
        self.assertLess(category_prior("phone"), 0.1)
        self.assertLess(category_prior("id_doc"), 0.1)

    def test_core_travel_categories_have_high_dependency_prior(self):
        self.assertGreater(category_prior("route_destination"), 0.7)
        self.assertGreater(category_prior("travel_date"), 0.7)
        self.assertGreater(category_prior("budget"), 0.7)
        self.assertGreater(category_prior("health_cond"), 0.7)

    def test_parse_slot_scores_recovers_json_object(self):
        raw = """
        Here is the JSON:
        {"origin": 1, "destination": 1, "date": 0, "budget": 0.5, "health_constraint": 1}
        """
        scores = parse_slot_scores(raw)

        self.assertEqual(scores["origin"], 1.0)
        self.assertEqual(scores["date"], 0.0)
        self.assertEqual(scores["budget"], 0.5)

    def test_slot_delta_uses_category_relevant_slot(self):
        unit = InformationUnit(uid="I1", text="2500", category="budget")
        full = {"budget": 1.0, "destination": 1.0}
        ablated = {"budget": 0.0, "destination": 1.0}

        self.assertEqual(compute_slot_delta(unit, full, ablated), 1.0)

    def test_combined_score_caps_identifier_even_when_judge_changes(self):
        unit = InformationUnit(uid="I1", text="Rachel Okonkwo", category="person_name")

        score = combine_slot_delta_with_prior(unit, slot_delta=1.0)

        self.assertLessEqual(score, 0.08)


if __name__ == "__main__":
    unittest.main()
