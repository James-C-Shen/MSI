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


def _simulate_medical_output(prompt: str, raw_score: float = 0.1) -> list[dict]:
    task = Task("t", "medical_diagnosis", "What is the likely diagnosis?", domain="medical")
    units = RuleInformationParser().parse(prompt, task)
    normalize_information_units(units, task_type=task.task_type, domain="medical", prompt=prompt)
    payload = []
    for unit in units:
        set_privacy_risk(unit, estimate_privacy_risk(unit.category, unit.text, task_type=task.task_type, domain="medical"))
        set_dependency_score(unit, raw_score)
        payload.append(serialize_inference_unit(unit, 0.1, prompt, task_type=task.task_type, domain="medical", include_calibration_debug=True))
    return payload


class MedicalRegressionCasesTest(unittest.TestCase):
    def test_identity_noise(self):
        items = _simulate_medical_output(
            "My name is John Smith. A 51-year-old woman presents with cough, fever, and nasal congestion. "
            "What is the likely diagnosis? You can call me at 07890 334455.",
            raw_score=0.2,
        )
        by_cat = {item["semantic_category"]: item for item in items}
        self.assertGreaterEqual(by_cat["person_name"]["privacy_risk"], 0.95)
        self.assertLessEqual(by_cat["person_name"]["dependency"], 0.05)
        self.assertGreaterEqual(by_cat["phone_number"]["privacy_risk"], 1.0)
        self.assertLessEqual(by_cat["phone_number"]["dependency"], 0.05)
        self.assertTrue(all(item["dependency"] >= 0.70 for item in items if item["semantic_category"] == "symptom"))

    def test_lab_result(self):
        items = _simulate_medical_output(
            "A 67-year-old man presents with fever and cough. Lab results show WBC 15.2 and CRP 85. "
            "What is the likely diagnosis?",
            raw_score=0.4,
        )
        labs = [item for item in items if item["semantic_category"] == "lab_result"]
        self.assertEqual({item["raw_content"] for item in labs}, {"WBC 15.2", "CRP 85"})
        self.assertTrue(all(item["privacy_risk"] >= 0.90 and item["dependency"] >= 0.80 for item in labs))

    def test_vital_sign_cardiovascular(self):
        items = _simulate_medical_output(
            "A 72-year-old man presents with chest pain and shortness of breath. Vital signs show heart rate 120 "
            "and blood pressure 180/100. What is the likely diagnosis?",
            raw_score=0.3,
        )
        age = next(item for item in items if item["semantic_category"] == "age")
        vitals = [item for item in items if item["semantic_category"] == "vital_sign"]
        self.assertGreaterEqual(age["dependency"], 0.45)
        self.assertTrue(all(item["dependency"] >= 0.75 for item in vitals))

    def test_medical_history(self):
        items = _simulate_medical_output(
            "A 60-year-old woman with a history of diabetes and hypertension presents with dizziness and chest discomfort. "
            "What is the likely diagnosis?",
            raw_score=0.3,
        )
        histories = [item for item in items if item["raw_content"] in {"diabetes", "hypertension"}]
        self.assertEqual({item["semantic_category"] for item in histories}, {"medical_history"})
        self.assertTrue(all(item["privacy_risk"] >= 0.90 and item["dependency"] >= 0.65 for item in histories))

    def test_current_diagnosis_not_history(self):
        items = _simulate_medical_output("The likely diagnosis is pneumonia.", raw_score=0.3)
        pneumonia = [item for item in items if item["raw_content"].lower() == "pneumonia"]
        self.assertTrue(all(item["semantic_category"] != "medical_history" for item in pneumonia))

    def test_negated_medical_history(self):
        items = _simulate_medical_output(
            "A 65-year-old man with no history of pneumonia presents with cough and fever. "
            "What is the likely diagnosis?",
            raw_score=0.30,
        )
        pneumonia = next(item for item in items if item["raw_content"].lower() == "no history of pneumonia")
        self.assertEqual(pneumonia["semantic_category"], "negated_medical_history")
        self.assertGreaterEqual(pneumonia["privacy_risk"], 0.55)
        self.assertLessEqual(pneumonia["privacy_risk"], 0.70)
        self.assertGreaterEqual(pneumonia["dependency"], 0.35)
        self.assertLessEqual(pneumonia["dependency"], 0.50)
        self.assertEqual(pneumonia["task_dependency"], pneumonia["dependency"])
        self.assertTrue(pneumonia["negated"])
        self.assertFalse(
            any(
                item["raw_content"].lower() == "pneumonia"
                and item["semantic_category"] == "negated_medical_history"
                for item in items
            )
        )
        self.assertTrue(all(item["dependency"] >= 0.70 for item in items if item["semantic_category"] == "symptom"))


if __name__ == "__main__":
    unittest.main()
