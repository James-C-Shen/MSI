import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_te_msi_validation import (
    load_budget_runs,
    render_budget_plot,
    summarize_parser_units,
    validate_information_units,
    write_budget_csv,
    write_html_report,
)


class ValidationScriptTests(unittest.TestCase):
    def test_information_unit_schema_validation(self) -> None:
        valid = {
            "id": "I1",
            "raw_content": "cough",
            "span": [0, 5],
            "semantic_category": "symptom",
            "role": "reasoning_evidence",
            "privacy_risk": 0.85,
            "task_dependency": 0.7,
            "source": ["te_msi_parser"],
        }
        self.assertEqual(validate_information_units([valid]), [])
        invalid = dict(valid)
        invalid["role"] = None
        self.assertIn("I1:role_is_null", validate_information_units([invalid]))

    def test_reports_are_written_without_pytest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = {
                "budget": 8,
                "successful_samples": 1,
                "failed_samples": 0,
                "utility_pass_rate": 1.0,
                "mean_fast_tie": 0.4,
                "mean_states_evaluated": 2.0,
                "cloud_api_calls": 2,
                "audit_rerank": {
                    "mean_audit_tie": 0.45,
                    "audit_selection_rate": 1.0,
                    "audit_rerank_change_rate": 0.5,
                },
            }
            output_root = root / "budget_sweep"
            budget_dir = output_root / "budget_8"
            budget_dir.mkdir(parents=True)
            (budget_dir / "search_summary.json").write_text(json.dumps(run), encoding="utf-8")
            runs = load_budget_runs(output_root, [8])
            self.assertEqual(runs[0]["mean_fast_tie"], 0.4)
            self.assertEqual(runs[0]["mean_audit_tie"], 0.45)
            self.assertEqual(runs[0]["audit_rerank_change_rate"], 0.5)
            csv_path = root / "budget_summary.csv"
            write_budget_csv(runs, csv_path)
            self.assertIn("utility_pass_rate", csv_path.read_text(encoding="utf-8"))
            html_path = root / "validation_report.html"
            write_html_report(html_path, {"rows": 1}, runs, None)
            self.assertIn("TE-MSI Validation Report", html_path.read_text(encoding="utf-8"))
            warning = render_budget_plot(runs, root / "budget_summary.png")
            self.assertTrue(warning is None or "matplotlib" in warning)

    def test_parser_summary_counts_units(self) -> None:
        row = {"sample_id": "s1", "dataset": "medqa"}
        task = {"task_id": "s1", "task_type": "medical_diagnosis", "domain": "medical"}
        units = [
            {
                "id": "I1",
                "raw_content": "cough",
                "semantic_category": "symptom",
                "privacy_risk": 0.85,
                "task_dependency": 0.7,
            },
            {
                "id": "I2",
                "raw_content": "What is the diagnosis?",
                "semantic_category": "task_goal",
                "privacy_risk": 0.1,
                "task_dependency": 0.65,
            },
        ]
        summary = summarize_parser_units(row, task, units, {"backend": "learned"}, [])
        self.assertEqual(summary["iu_count"], 2)
        self.assertEqual(summary["categories"], {"symptom": 1, "task_goal": 1})
        self.assertEqual(summary["nonzero_dependency"], 2)


if __name__ == "__main__":
    unittest.main()
