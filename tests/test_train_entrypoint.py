import json
import tempfile
import unittest
from pathlib import Path

from msi_platform.train import run_training


class TrainEntrypointTests(unittest.TestCase):
    def test_run_training_loads_dataset_and_writes_model_weights(self):
        record = {
            "id": "train-1",
            "task": "treatment_advice",
            "description": "生成治疗建议",
            "utility_threshold": 0.75,
            "prompt": "synthetic",
            "units": [
                {"unit_id": "u1", "category": "patient_identity", "text": "张三", "task_utility": 0.05, "privacy_risk": 0.95},
                {"unit_id": "u2", "category": "disease", "text": "HIV", "task_utility": 0.45, "privacy_risk": 0.35},
                {"unit_id": "u3", "category": "lab_indicator", "text": "CD4=123", "task_utility": 0.35, "privacy_risk": 0.25},
                {"unit_id": "u4", "category": "task_goal", "text": "生成治疗建议", "task_utility": 0.25, "privacy_risk": 0.05},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "train.jsonl"
            model_path = Path(tmp) / "policy.json"
            dataset_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            summary = run_training(dataset_path, epochs=120, seed=11, output_path=model_path)
            saved = json.loads(model_path.read_text(encoding="utf-8"))

        self.assertEqual(summary["num_examples"], 1.0)
        self.assertIn("average_reward_before", summary)
        self.assertIn("average_reward_after", summary)
        self.assertGreater(summary["average_reward_after"], summary["average_reward_before"])
        self.assertIn("weights", saved)
        self.assertIn("bias", saved["weights"])

    def test_run_training_supports_mdp_q_learning_algorithm(self):
        record = {
            "id": "train-2",
            "task": "treatment_advice",
            "description": "生成治疗建议",
            "utility_threshold": 0.75,
            "prompt": "synthetic",
            "units": [
                {"unit_id": "u1", "category": "patient_identity", "text": "张三", "task_utility": 0.05, "privacy_risk": 0.95},
                {"unit_id": "u2", "category": "disease", "text": "HIV", "task_utility": 0.45, "privacy_risk": 0.35},
                {"unit_id": "u3", "category": "lab_indicator", "text": "CD4=123", "task_utility": 0.35, "privacy_risk": 0.25},
                {"unit_id": "u4", "category": "task_goal", "text": "生成治疗建议", "task_utility": 0.25, "privacy_risk": 0.05},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "train.jsonl"
            dataset_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            summary = run_training(dataset_path, algorithm="q_learning", epochs=120, seed=13)

        self.assertEqual(summary["algorithm"], "q_learning")
        self.assertGreater(summary["average_reward_after"], summary["average_reward_before"])


if __name__ == "__main__":
    unittest.main()
