import unittest

from scripts.convert_nlice_to_dependency import RuleInformationParser, convert_row


class NLICEConversionTests(unittest.TestCase):
    def test_convert_row_filters_task_goal_and_fills_roles(self):
        row = {
            "csv_index": 42,
            "question_init": "A 51-year-old woman presents the symptoms of cough, pain, nasal congestion. What is the likely diagnosis?",
            "seed_evidence": "pain",
            "symptoms_mask": ["pain"],
            "symptoms_remain": ["cough", "nasal congestion"],
        }

        record = convert_row(row, RuleInformationParser())

        self.assertIsNotNone(record)
        units = record["information_units"]
        self.assertEqual(
            [(unit["raw_content"], unit["semantic_category"], unit["role"]) for unit in units],
            [
                ("51-year-old", "age", "reasoning_evidence"),
                ("woman", "gender", "reasoning_evidence"),
                ("cough", "symptom", "reasoning_evidence"),
                ("pain", "symptom", "reasoning_evidence"),
                ("nasal congestion", "symptom", "reasoning_evidence"),
            ],
        )
        self.assertEqual(len(record["dependency_labels"]), len(units))
        self.assertNotIn("task_goal", {unit["semantic_category"] for unit in units})
        self.assertTrue(all(unit["privacy_risk"] == 0.0 for unit in units))
        self.assertTrue(all(unit["task_dependency"] == 0.0 for unit in units))

        metadata = record["metadata"]
        self.assertEqual(metadata["dataset"], "nlice")
        self.assertEqual(metadata["supervision"], "weak_shapley_style")
        self.assertEqual(metadata["seed_evidence"], "pain")
        self.assertEqual(metadata["symptoms_mask"], ["pain"])
        self.assertEqual(metadata["symptoms_remain"], ["cough", "nasal congestion"])

    def test_seed_symptom_label_is_highest(self):
        row = {
            "list_index": 7,
            "question_init": "A 29-year-old woman presents the symptoms of fever, diarrhea, fatigue. What is the likely diagnosis?",
            "seed_evidence": "diarrhea",
            "symptoms_mask": ["diarrhea"],
            "symptoms_remain": ["fever", "fatigue"],
        }

        record = convert_row(row, RuleInformationParser())

        by_text = {
            unit["raw_content"]: label
            for unit, label in zip(record["information_units"], record["dependency_labels"])
        }
        self.assertGreater(by_text["diarrhea"], by_text["fever"])
        self.assertGreater(by_text["diarrhea"], by_text["fatigue"])
        self.assertGreater(by_text["fever"], by_text["29-year-old"])


if __name__ == "__main__":
    unittest.main()
