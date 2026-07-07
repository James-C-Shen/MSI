import unittest

from scripts.shapley_label import build_schema_dependency_record
from te_msi.schemas import InformationUnit


class MedicalSchemaLabelingTest(unittest.TestCase):
    def test_medical_schema_labels_symptoms_and_task_goal(self):
        prompt = (
            "A 51-year-old woman presents with cough, pain, and nasal congestion. "
            "What is the likely diagnosis?"
        )
        units = [
            InformationUnit("I1", "51-year-old", "age", start=2, end=13),
            InformationUnit("I2", "woman", "gender", start=14, end=19),
            InformationUnit("I3", "cough", "symptom", start=34, end=39),
            InformationUnit("I4", "pain", "symptom", start=41, end=45),
            InformationUnit("I5", "nasal congestion", "symptom", start=51, end=67),
            InformationUnit("I6", "What is the likely diagnosis?", "task_goal", start=69, end=98),
        ]
        record = build_schema_dependency_record(
            prompt=prompt,
            units=units,
            task_type="medical_diagnosis",
            instruction="What is the likely diagnosis?",
            label_mode="schema_shapley_calibrated",
            shapley_samples=24,
            seed=7,
        )
        labels = {
            iu["text"]: label
            for iu, label in zip(record["information_units"], record["dependency_labels"])
        }
        self.assertGreaterEqual(labels["cough"], 0.75)
        self.assertGreaterEqual(labels["pain"], 0.75)
        self.assertGreaterEqual(labels["nasal congestion"], 0.75)
        self.assertGreaterEqual(labels["What is the likely diagnosis?"], 0.65)
        self.assertGreaterEqual(labels["51-year-old"], 0.35)
        self.assertGreaterEqual(labels["woman"], 0.20)
        self.assertEqual(record["metadata"]["schema_task_type"], "medical_diagnosis")
        self.assertTrue(all(item["aligned_slots"] for item in record["label_debug"]))


if __name__ == "__main__":
    unittest.main()
