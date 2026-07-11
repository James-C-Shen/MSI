import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_audit_tie import _existing_attacker_diagnostics


class AuditResumeDiagnosticsTests(unittest.TestCase):
    def test_prefers_model_load_evidence_from_existing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "policy_results_with_audit_tie.jsonl"
            output.write_text(json.dumps({
                "sample_id": "s1",
                "policy_name": "bootstrap",
                "audit_tie": {
                    "attacker": {
                        "model_load_count": 1,
                        "forward_batch_count": 10,
                        "scored_candidate_count": 20,
                    }
                },
            }) + "\n", encoding="utf-8")
            (output.parent / "attacker_diagnostics.json").write_text(json.dumps({
                "model_load_count": 0,
                "forward_batch_count": 0,
                "scored_candidate_count": 0,
            }), encoding="utf-8")
            diagnostics = _existing_attacker_diagnostics(output)
        self.assertEqual(diagnostics["model_load_count"], 1)
        self.assertEqual(diagnostics["forward_batch_count"], 10)


if __name__ == "__main__":
    unittest.main()
