"""Fast-TIE integration tests for ActionComparisonRunner without real models."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.inspect_action_comparison import main as inspect_main
from scripts.inspect_action_comparison import render_fast_tie_units, validate_comparison
from te_msi.pipeline.action_comparison import ActionComparisonRunner
from tests.test_te_msi_action_comparison_dry_run import INSTRUCTION, POLICY_NAMES, PROMPT, _parsed


def _runner(exposure_estimator="both"):
    return ActionComparisonRunner(
        checkpoint_dir="checkpoints",
        backbone_path="backbone",
        cloud_model_path="cloud",
        local_model_path="local",
        device="cpu",
        dry_run=True,
        run_cloud=False,
        skip_local_refine=True,
        exposure_estimator=exposure_estimator,
        embedding_model_path=None,
        enable_exposure_embeddings=False,
    )


class FastTIEActionComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        with patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            self.output = _runner().run(PROMPT, "medical_diagnosis", INSTRUCTION)
        self.by_name = {result["policy_name"]: result for result in self.output["policy_results"]}

    def test_default_both_mode_includes_simple_and_fast_tie(self) -> None:
        for result in self.output["policy_results"]:
            self.assertIn("simple_exposure", result)
            self.assertIn("fast_tie", result)
            self.assertEqual(result["fast_tie"]["estimator"], "fast_tie_v1")
            self.assertEqual(
                result["fast_tie"]["estimator_type"],
                "lightweight_task_aware_exposure_surrogate",
            )
        runtime = self.output["metadata"]["fast_tie_runtime"]
        self.assertTrue(runtime["enabled"])
        self.assertEqual(runtime["semantic_model_load_count"], 0)

    def test_all_retain_is_highest_fast_tie_policy(self) -> None:
        baseline = self.by_name["all_retain"]["fast_tie"]["total_exposure"]
        self.assertGreater(baseline, self.by_name["bootstrap"]["fast_tie"]["total_exposure"])
        self.assertEqual(self.output["comparison_summary"]["highest_fast_tie_policy"], "all_retain")
        self.assertEqual(self.output["comparison_summary"]["sorted_by_fast_tie"][-1], "all_retain")

    def test_bootstrap_exact_and_local_unit_features(self) -> None:
        units = {
            unit["unit_id"]: unit
            for unit in self.by_name["bootstrap"]["fast_tie"]["unit_exposures"]
        }
        self.assertEqual(units["I1"]["direct_visibility"], 0.0)
        self.assertEqual(units["I2"]["direct_visibility"], 0.35)
        # ActionComparisonRunner reports the request-aware residual over
        # direct visibility.  Any recoverability already represented by the
        # direct component is therefore zero here (unlike the candidate proxy).
        self.assertEqual(units["I2"]["recoverability"], 0.0)
        self.assertEqual(units["I4"]["direct_visibility"], 1.0)
        self.assertEqual(units["I4"]["recoverability"], 0.0)
        self.assertEqual(units["I4"]["semantic_preservation"], 1.0)

    def test_fast_tie_inspector_checks_and_unit_rendering(self) -> None:
        report = validate_comparison(
            self.output,
            expect_dry_run=True,
            expected_policies=POLICY_NAMES,
            forbidden_protected_cloud_strings=["John Smith"],
            require_negated_history_preserved=True,
            check_fast_tie=True,
            check_fast_tie_range=True,
            check_fast_tie_ordering=True,
            strict=True,
        )
        self.assertTrue(report.ok, report.errors)
        rendered = render_fast_tie_units(self.output)
        self.assertIn("[bootstrap unit exposure]", rendered)
        self.assertIn("I1 person_name local", rendered)
        self.assertIn("V=0.0000", rendered)

    def test_exposure_modes_can_disable_outputs(self) -> None:
        with patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            simple = _runner("simple").run(PROMPT, "medical_diagnosis", INSTRUCTION, policy_names=["bootstrap"])
            fast = _runner("fast_tie_v1").run(PROMPT, "medical_diagnosis", INSTRUCTION, policy_names=["bootstrap"])
            none = _runner("none").run(PROMPT, "medical_diagnosis", INSTRUCTION, policy_names=["bootstrap"])
        self.assertIn("simple_exposure", simple["policy_results"][0])
        self.assertNotIn("fast_tie", simple["policy_results"][0])
        self.assertNotIn("simple_exposure", fast["policy_results"][0])
        self.assertIn("fast_tie", fast["policy_results"][0])
        self.assertNotIn("simple_exposure", none["policy_results"][0])
        self.assertNotIn("fast_tie", none["policy_results"][0])

    def test_inspector_cli_accepts_all_fast_tie_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "comparison.json"
            output_path.write_text(json.dumps(self.output), encoding="utf-8")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = inspect_main(
                    [
                        str(output_path),
                        "--expect-dry-run",
                        "--expected-policies",
                        ",".join(POLICY_NAMES),
                        "--check-fast-tie",
                        "--check-fast-tie-range",
                        "--check-fast-tie-ordering",
                        "--print-table",
                        "--print-fast-tie-units",
                        "--strict",
                    ]
                )
            self.assertEqual(code, 0)
            rendered = stdout.getvalue()
            self.assertIn("Fast-TIE Exposure Comparison", rendered)
            self.assertIn("[bootstrap unit exposure]", rendered)


if __name__ == "__main__":
    unittest.main()
