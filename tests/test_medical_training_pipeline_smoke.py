import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class MedicalTrainingPipelineSmokeTest(unittest.TestCase):
    def test_generate_and_label_medical_prompts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_path = Path(tmpdir) / "medical_prompts.jsonl"
            label_path = Path(tmpdir) / "medical_labels.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    "scripts/generate_medical_prompts.py",
                    "--output",
                    str(prompt_path),
                    "--num-samples",
                    "12",
                    "--seed",
                    "3",
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "scripts/shapley_label.py",
                    "--input",
                    str(prompt_path),
                    "--output",
                    str(label_path),
                    "--task-type",
                    "medical_diagnosis",
                    "--instruction",
                    "What is the likely diagnosis?",
                    "--label-mode",
                    "schema_shapley_calibrated",
                    "--medical-shapley-samples",
                    "8",
                    "--disable-llm-judge",
                ],
                check=True,
            )
            records = [
                json.loads(line)
                for line in label_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(records), 8)
            first = records[0]
            self.assertEqual(first["task"]["task_type"], "medical_diagnosis")
            self.assertEqual(len(first["information_units"]), len(first["dependency_labels"]))
            self.assertIn("label_debug", first)


if __name__ == "__main__":
    unittest.main()
