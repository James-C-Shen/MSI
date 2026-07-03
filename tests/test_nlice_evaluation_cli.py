import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class NLICEEvaluationCLITests(unittest.TestCase):
    def test_cli_evaluates_dependency_labels(self):
        record = {
            "information_units": [
                {"raw_content": "51-year-old", "semantic_category": "age"},
                {"raw_content": "cough", "semantic_category": "symptom"},
                {"raw_content": "pain", "semantic_category": "symptom"},
                {"raw_content": "nasal congestion", "semantic_category": "symptom"},
            ],
            "dependency_labels": [0.05, 0.30, 0.90, 0.20],
            "metadata": {
                "seed_evidence": "pain",
                "symptoms_mask": ["pain"],
                "symptoms_remain": ["cough", "nasal congestion"],
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "nlice.jsonl"
            input_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "scripts/evaluate_nlice_dependency.py",
                    "--input",
                    str(input_path),
                    "--score-field",
                    "labels",
                ],
                capture_output=True,
                text=True,
            )

        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["records"], 1)
        self.assertEqual(payload["seed_top1_rate"], 1.0)
        self.assertEqual(payload["masked_above_remain_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
