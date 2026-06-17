import json
import tempfile
import unittest
from pathlib import Path

from msi_platform.dataset import JsonlInformationDataset


class JsonlInformationDatasetTests(unittest.TestCase):
    def test_dataset_loads_explicit_information_units(self):
        record = {
            "id": "toy-1",
            "task": "treatment_advice",
            "description": "生成治疗建议",
            "utility_threshold": 0.75,
            "prompt": "ignored when units are provided",
            "units": [
                {
                    "unit_id": "u1",
                    "category": "patient_identity",
                    "text": "张三",
                    "task_utility": 0.05,
                    "privacy_risk": 0.95,
                },
                {
                    "unit_id": "u2",
                    "category": "disease",
                    "text": "HIV",
                    "task_utility": 0.45,
                    "privacy_risk": 0.35,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            examples = list(JsonlInformationDataset(path))

        self.assertEqual(examples[0].example_id, "toy-1")
        self.assertEqual(examples[0].task.name, "treatment_advice")
        self.assertEqual(examples[0].units[1].category, "disease")

    def test_dataset_parses_prompt_when_units_are_absent(self):
        record = {
            "id": "toy-2",
            "task": "treatment_advice",
            "description": "生成治疗建议",
            "utility_threshold": 0.75,
            "prompt": "张三昨天在北京协和医院确诊HIV，请根据CD4=123生成治疗建议。",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            examples = list(JsonlInformationDataset(path))

        self.assertGreaterEqual(len(examples[0].units), 5)
        self.assertIn("lab_indicator", {unit.category for unit in examples[0].units})


if __name__ == "__main__":
    unittest.main()

