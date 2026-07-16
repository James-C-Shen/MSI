"""Dry-run and model-reuse tests for TE-MSI action comparison."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.inspect_action_comparison import (
    main as inspect_main,
    render_console_table,
    render_markdown_summary,
    validate_comparison,
)
from te_msi.pipeline.action_comparison import ActionComparisonRunner, get_cloud_boundary_text
from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline


PROMPT = (
    "My name is John Smith. A 65-year-old man with no history of pneumonia "
    "presents with cough and fever. What is the likely diagnosis?"
)
INSTRUCTION = "What is the likely diagnosis?"
POLICY_NAMES = ["bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"]
PROTECTED_POLICIES = ["bootstrap", "privacy_first", "utility_first", "abstract_clinical"]


def _parsed() -> dict:
    return {
        "task": {
            "task_id": "inf-001",
            "task_type": "medical_diagnosis",
            "instruction": INSTRUCTION,
            "domain": "medical",
            "utility_threshold": 0.8,
            "metadata": {},
        },
        "prompt": PROMPT,
        "information_units": [
            {"id": "I1", "raw_content": "John Smith", "semantic_category": "person_name", "privacy_risk": 0.95, "task_dependency": 0.01, "dependency": 0.01},
            {"id": "I2", "raw_content": "65-year-old", "semantic_category": "age", "privacy_risk": 0.45, "task_dependency": 0.45, "dependency": 0.45},
            {"id": "I3", "raw_content": "man", "semantic_category": "gender", "privacy_risk": 0.35, "task_dependency": 0.2, "dependency": 0.2},
            {"id": "I4", "raw_content": "no history of pneumonia", "semantic_category": "negated_medical_history", "privacy_risk": 0.6, "task_dependency": 0.5, "dependency": 0.5, "negated": True},
            {"id": "I5", "raw_content": "cough", "semantic_category": "symptom", "privacy_risk": 0.85, "task_dependency": 0.75, "dependency": 0.75},
            {"id": "I6", "raw_content": "fever", "semantic_category": "symptom", "privacy_risk": 0.85, "task_dependency": 0.75, "dependency": 0.75},
            {"id": "I7", "raw_content": INSTRUCTION, "semantic_category": "task_goal", "privacy_risk": 0.1, "task_dependency": 0.71, "dependency": 0.71},
        ],
    }


def _runner(**overrides) -> ActionComparisonRunner:
    options = {
        "checkpoint_dir": "checkpoints",
        "backbone_path": "/home/shenchenxi/models/all-MiniLM-L6-v2",
        "cloud_model_path": "/home/shenchenxi/models/Meta-Llama-3-8B-Instruct",
        "local_model_path": "/home/shenchenxi/models/Qwen2.5-7B-Instruct",
        "device": "cpu",
        "dry_run": True,
        "run_cloud": False,
        "skip_local_refine": True,
    }
    options.update(overrides)
    return ActionComparisonRunner(**options)


def _actions(result: dict) -> dict[str, str]:
    return {
        str(unit["unit_id"]): str(unit["action"])
        for unit in result["allocation_policy"]["allocated_units"]
    }


def _visible_contents(result: dict) -> list[str]:
    return [str(unit["content"]) for unit in result["cloud_observation"]["visible_information_units"]]


class ActionComparisonDryRunTests(unittest.TestCase):
    def setUp(self) -> None:
        with patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            self.output = _runner().run(PROMPT, "medical_diagnosis", INSTRUCTION)
        self.by_name = {result["policy_name"]: result for result in self.output["policy_results"]}

    def test_action_comparison_returns_five_policies(self) -> None:
        self.assertEqual(len(self.output["policy_results"]), 5)
        self.assertEqual(list(self.by_name), POLICY_NAMES)

    def test_each_policy_has_required_fields(self) -> None:
        required = {
            "policy_name",
            "allocation_policy",
            "cloud_observation",
            "minimal_cloud_request",
            "simple_exposure",
            "fast_tie",
            "cloud_response",
            "final_response",
            "metadata",
        }
        for result in self.output["policy_results"]:
            self.assertTrue(required.issubset(result), result["policy_name"])

    def test_dry_run_does_not_load_models(self) -> None:
        with (
            patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()),
            patch(
                "te_msi.pipeline.action_comparison.HFChatModelClient",
                side_effect=AssertionError("dry-run instantiated an LLM client"),
            ) as client,
        ):
            output = _runner().run(PROMPT, "medical_diagnosis", INSTRUCTION)
        client.assert_not_called()
        self.assertEqual(
            output["metadata"]["model_loading"],
            {
                "cloud_model_loaded": False,
                "local_model_loaded": False,
                "cloud_model_reused_across_policies": False,
                "cloud_client_instances": 0,
                "cloud_generate_calls": 0,
            },
        )

    def test_all_retain_exposes_identity_by_design(self) -> None:
        result = self.by_name["all_retain"]
        self.assertIn("John Smith", result["minimal_cloud_request"])
        self.assertIn("John Smith", "\n".join(_visible_contents(result)))

    def test_protected_policies_hide_identity(self) -> None:
        for policy_name in PROTECTED_POLICIES:
            result = self.by_name[policy_name]
            self.assertNotIn("John Smith", result["minimal_cloud_request"], policy_name)
            self.assertNotIn("John Smith", "\n".join(_visible_contents(result)), policy_name)

    def test_negated_history_preserved(self) -> None:
        for policy_name, result in self.by_name.items():
            negated = [
                unit
                for unit in result["allocation_policy"]["allocated_units"]
                if unit["semantic_category"] == "negated_medical_history" and unit["visible_to_cloud"]
            ]
            for unit in negated:
                self.assertIn("no history of pneumonia", unit["transformed_content"], policy_name)
                self.assertNotEqual(unit["transformed_content"], "[obfuscated negated_medical_history]")
                self.assertIn("no history of pneumonia", result["minimal_cloud_request"], policy_name)

    def test_policy_action_distributions_and_unit_actions(self) -> None:
        expected = {
            "bootstrap": {"I1": "local", "I2": "obfuscate", "I3": "local", "I4": "obfuscate", "I5": "retain", "I6": "retain", "I7": "retain"},
            "all_retain": {f"I{index}": "retain" for index in range(1, 8)},
            "privacy_first": {"I1": "local", "I2": "obfuscate", "I3": "local", "I4": "obfuscate", "I5": "abstract", "I6": "abstract", "I7": "retain"},
            "utility_first": {"I1": "local", "I2": "retain", "I3": "local", "I4": "obfuscate", "I5": "retain", "I6": "retain", "I7": "retain"},
            "abstract_clinical": {"I1": "local", "I2": "obfuscate", "I3": "obfuscate", "I4": "obfuscate", "I5": "abstract", "I6": "abstract", "I7": "retain"},
        }
        for policy_name, actions in expected.items():
            self.assertEqual(_actions(self.by_name[policy_name]), actions, policy_name)
            expected_distribution = {action: list(actions.values()).count(action) for action in ("local", "abstract", "obfuscate", "retain")}
            self.assertEqual(
                self.by_name[policy_name]["metadata"]["action_distribution"],
                expected_distribution,
                policy_name,
            )

    def test_bootstrap_matches_single_pipeline(self) -> None:
        pipeline = TEMSIPipeline(
            checkpoint_dir="checkpoints",
            backbone_path="backbone",
            cloud_model_path="cloud",
            local_model_path="local",
            device="cpu",
            dry_run=True,
            skip_local_refine=True,
        )
        with patch("te_msi.pipeline.te_msi_pipeline.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            single = pipeline.run(PROMPT, "medical_diagnosis", INSTRUCTION).to_dict()
        comparison = self.by_name["bootstrap"]
        fields = ("unit_id", "action", "transformed_content", "visible_to_cloud")
        single_units = [{field: unit[field] for field in fields} for unit in single["allocation_policy"]["allocated_units"]]
        comparison_units = [{field: unit[field] for field in fields} for unit in comparison["allocation_policy"]["allocated_units"]]
        self.assertEqual(comparison_units, single_units)
        boundary_fields = ("id", "content", "semantic_category", "action")
        comparison_visible = [
            {field: unit[field] for field in boundary_fields}
            for unit in comparison["cloud_observation"]["visible_information_units"]
        ]
        single_visible = [
            {field: unit[field] for field in boundary_fields}
            for unit in single["cloud_observation"]["visible_information_units"]
        ]
        self.assertEqual(comparison_visible, single_visible)
        self.assertEqual(comparison["minimal_cloud_request"], single["minimal_cloud_request"])

    def test_simple_exposure_ordering_and_summary(self) -> None:
        exposures = {name: result["simple_exposure"]["total_exposure"] for name, result in self.by_name.items()}
        self.assertGreater(exposures["all_retain"], exposures["bootstrap"])
        self.assertGreater(exposures["all_retain"], exposures["privacy_first"])
        self.assertGreater(exposures["all_retain"], exposures["abstract_clinical"])
        self.assertEqual(self.output["comparison_summary"]["highest_exposure_policy"], "all_retain")
        summary = {item["policy_name"]: item for item in self.output["comparison_summary"]["policies"]}
        self.assertTrue(summary["all_retain"]["identity_visible_to_cloud"])
        for policy_name in PROTECTED_POLICIES:
            self.assertFalse(summary[policy_name]["identity_visible_to_cloud"], policy_name)
            self.assertTrue(summary[policy_name]["negated_history_preserved"], policy_name)

    def test_dry_run_placeholders(self) -> None:
        for result in self.output["policy_results"]:
            self.assertEqual(result["cloud_response"], "[DRY_RUN] Cloud inference skipped.")
            self.assertEqual(result["final_response"], "[DRY_RUN] Local refinement skipped.")

    def test_policy_filter(self) -> None:
        with patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            output = _runner().run(
                PROMPT,
                "medical_diagnosis",
                INSTRUCTION,
                policy_names=["bootstrap", "privacy_first"],
            )
        self.assertEqual([result["policy_name"] for result in output["policy_results"]], ["bootstrap", "privacy_first"])

    def test_inspector_validation_table_and_markdown(self) -> None:
        report = validate_comparison(
            self.output,
            expect_dry_run=True,
            expected_policies=POLICY_NAMES,
            forbidden_protected_cloud_strings=["John Smith"],
            require_negated_history_preserved=True,
            check_exposure_ordering=True,
            strict=True,
        )
        self.assertTrue(report.ok, report.errors)
        table = render_console_table(self.output)
        self.assertIn("Policy Comparison", table)
        self.assertIn("[bootstrap]", table)
        self.assertIn("age: older adult", table)
        markdown = render_markdown_summary(self.output, report)
        self.assertIn("# TE-MSI Action Comparison Summary", markdown)
        self.assertIn("| all_retain |", markdown)
        self.assertNotIn("True Information Exposure", markdown)

    def test_inspector_returns_nonzero_for_protected_cloud_leak(self) -> None:
        leaked = copy.deepcopy(self.output)
        leaked["policy_results"][0]["minimal_cloud_request"] += "\nJohn Smith"
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "comparison.json"
            input_path.write_text(json.dumps(leaked), encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                code = inspect_main(
                    [
                        str(input_path),
                        "--expect-dry-run",
                        "--forbid-protected-cloud-string",
                        "John Smith",
                        "--strict",
                    ]
                )
        self.assertNotEqual(code, 0)

    def test_inspector_cli_writes_markdown_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "comparison.json"
            summary_path = Path(tmp_dir) / "summary.md"
            input_path.write_text(json.dumps(self.output), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                code = inspect_main(
                    [
                        "--input",
                        str(input_path),
                        "--expect-dry-run",
                        "--expected-policies",
                        ",".join(POLICY_NAMES),
                        "--forbid-protected-cloud-string",
                        "John Smith",
                        "--require-negated-history-preserved",
                        "--check-exposure-ordering",
                        "--out-summary",
                        str(summary_path),
                        "--strict",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(summary_path.exists())
            self.assertIn("## Policy Comparison", summary_path.read_text(encoding="utf-8"))


class ActionComparisonCloudClientReuseTests(unittest.TestCase):
    def test_real_cloud_comparison_reuses_one_client_and_skips_local_model(self) -> None:
        class FakeCloudClient:
            instances = 0
            generate_calls = 0
            unload_calls = 0

            def __init__(self, *args, **kwargs) -> None:
                del args, kwargs
                type(self).instances += 1

            def generate(self, request: str) -> str:
                type(self).generate_calls += 1
                return f"cloud response for request {len(request)}"

            def unload(self) -> None:
                type(self).unload_calls += 1

        with (
            patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()) as parse_mock,
            patch("te_msi.pipeline.action_comparison.HFChatModelClient", FakeCloudClient),
        ):
            output = _runner(dry_run=False, run_cloud=True).run(PROMPT, "medical_diagnosis", INSTRUCTION)

        self.assertEqual(parse_mock.call_count, 1)
        self.assertEqual(FakeCloudClient.instances, 1)
        self.assertEqual(FakeCloudClient.generate_calls, 5)
        self.assertEqual(FakeCloudClient.unload_calls, 1)
        loading = output["metadata"]["model_loading"]
        self.assertTrue(loading["cloud_model_loaded"])
        self.assertFalse(loading["local_model_loaded"])
        self.assertTrue(loading["cloud_model_reused_across_policies"])
        self.assertEqual(loading["cloud_client_instances"], 1)
        for result in output["policy_results"]:
            self.assertEqual(result["final_response"], result["cloud_response"])
            self.assertTrue(result["metadata"]["skip_local_refine"])
        report = validate_comparison(
            output,
            expect_real=True,
            expected_policies=POLICY_NAMES,
            forbidden_protected_cloud_strings=["John Smith"],
            require_negated_history_preserved=True,
            check_exposure_ordering=True,
            strict=True,
        )
        self.assertTrue(report.ok, report.errors)

    def test_real_comparison_rejects_local_refinement(self) -> None:
        runner = _runner(dry_run=False, run_cloud=True, skip_local_refine=False)
        with self.assertRaisesRegex(ValueError, "cloud-only"):
            runner.run(PROMPT, "medical_diagnosis", INSTRUCTION)


if __name__ == "__main__":
    unittest.main()
