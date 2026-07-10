import json
import tempfile
import unittest
from pathlib import Path

from te_msi.data.pri_ddxplus_nlice import iter_json_records, prepare_benchmark_samples


RECORD = {
    "age": 51, "sex": "F", "question_init": "A patient has cough. What is the diagnosis?",
    "symptoms": ["cough"], "antecedents": [], "correct_answer": "Pneumonia",
    "options": ["Pneumonia", "Migraine"],
}


class PriNliceAdapterTests(unittest.TestCase):
    def test_json_array_and_wrapped_object(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, value in (("array.json", [RECORD]), ("wrapped.json", {"data": [RECORD]})):
                path = Path(directory) / name
                path.write_text(json.dumps(value), encoding="utf-8")
                self.assertEqual(len(list(iter_json_records(path))), 1)

    def test_jsonl_skips_bad_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text(json.dumps(RECORD) + "\n{bad\n" + json.dumps(RECORD), encoding="utf-8")
            warning_log = []
            self.assertEqual(len(list(iter_json_records(path, warning_log))), 2)
            self.assertTrue(warning_log)

    def test_prepare_is_deterministic_and_augments_exact_ratio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            records = [{**RECORD, "correct_answer": f"Dx{i % 3}", "options": [f"Dx{i % 3}", "Other"]} for i in range(12)]
            path.write_text(json.dumps(records), encoding="utf-8")
            first, manifest = prepare_benchmark_samples(path, 8, seed=7, identity_augmentation_ratio=0.25)
            second, _ = prepare_benchmark_samples(path, 8, seed=7, identity_augmentation_ratio=0.25)
            self.assertEqual(first, second)
            self.assertEqual(manifest["identity_augmented_count"], 2)
            self.assertTrue(all(row["clinical_prompt"] in row["prompt"] for row in first))


if __name__ == "__main__":
    unittest.main()
