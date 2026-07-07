import unittest

from scripts.run_inference import (
    normalize_information_units,
    serialize_inference_unit,
    set_dependency_score,
    set_privacy_risk,
)
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.privacy.privacy_risk import estimate_privacy_risk
from te_msi.schemas import Task


class MedicalInferenceOutputTest(unittest.TestCase):
    def test_medical_inference_schema_privacy_and_dependency_sync(self):
        prompt = (
            "A 29-year-old woman presents with fever, diarrhea, underweight, pain, and fatigue. "
            "What is the likely diagnosis?"
        )
        task = Task("med-test", "medical_diagnosis", "What is the likely diagnosis?", domain="medical")
        units = RuleInformationParser().parse(prompt, task)
        normalize_information_units(units, task_type="medical_diagnosis")
        self.assertTrue(any(unit.category == "symptom" for unit in units))
        for idx, unit in enumerate(units):
            set_privacy_risk(
                unit,
                estimate_privacy_risk(unit.category, unit.text, task_type="medical_diagnosis"),
            )
            set_dependency_score(unit, 0.1 * (idx + 1))
        serialized = [
            serialize_inference_unit(unit, attention=0.1, prompt=prompt, task_type="medical_diagnosis")
            for unit in units
        ]
        symptom_items = [item for item in serialized if item["semantic_category"] == "symptom"]
        self.assertTrue(symptom_items)
        self.assertTrue(all(item["privacy_risk"] >= 0.8 for item in symptom_items))
        self.assertTrue(all(item["task_dependency"] == item["dependency"] for item in serialized))
        self.assertTrue(all("span" in item and "raw_content" in item for item in serialized))


if __name__ == "__main__":
    unittest.main()
