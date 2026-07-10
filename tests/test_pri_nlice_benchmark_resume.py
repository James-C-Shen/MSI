import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_pri_ddxplus_benchmark import _completed_sample_ids, _existing_result_keys


class BenchmarkResumeTests(unittest.TestCase):
    def test_partial_sample_tracks_existing_rows_without_marking_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy_results.jsonl"
            rows = [
                {"status": "ok", "sample_id": "s1", "policy_name": "all_retain"},
                {"status": "ok", "sample_id": "s1", "policy_name": "bootstrap"},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            expected = {"all_retain", "bootstrap", "privacy_first"}
            self.assertEqual(_completed_sample_ids(path, expected), set())
            self.assertEqual(
                _existing_result_keys(path),
                {("s1", "all_retain"), ("s1", "bootstrap")},
            )


if __name__ == "__main__":
    unittest.main()
