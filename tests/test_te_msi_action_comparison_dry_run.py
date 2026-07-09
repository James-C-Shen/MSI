"""Dry-run tests for TE-MSI action comparison runner."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from te_msi.pipeline.action_comparison import ActionComparisonRunner


PROMPT = "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?"


def _parsed() -> dict:
    return {
        "task": {
            "task_id": "inf-001",
            "task_type": "medical_diagnosis",
            "instruction": "What is the likely diagnosis?",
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
            {"id": "I7", "raw_content": "What is the likely diagnosis?", "semantic_category": "task_goal", "privacy_risk": 0.1, "task_dependency": 0.71, "dependency": 0.71},
        ],
    }


class ActionComparisonDryRunTests(unittest.TestCase):
    def test_dry_run_outputs_five_policy_results(self) -> None:
        runner = ActionComparisonRunner(
            checkpoint_dir="checkpoints",
            backbone_path="/home/shenchenxi/models/all-MiniLM-L6-v2",
            cloud_model_path="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct",
            local_model_path="/home/shenchenxi/models/Qwen2.5-7B-Instruct",
            dry_run=True,
        )
        with patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            output = runner.run(PROMPT, "medical_diagnosis", "What is the likely diagnosis?")

        self.assertEqual(len(output["policy_results"]), 5)
        self.assertTrue(output["metadata"]["threat_model"]["local_trusted"])
        self.assertTrue(output["metadata"]["threat_model"]["final_response_may_use_local_private_info"])
        by_name = {result["policy_name"]: result for result in output["policy_results"]}
        self.assertEqual(set(by_name), {"bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"})
        for result in output["policy_results"]:
            self.assertIn("allocation_policy", result)
            self.assertIn("cloud_observation", result)
            self.assertIn("minimal_cloud_request", result)
            self.assertIn("simple_exposure", result)
            self.assertIn("DRY_RUN", result["cloud_response"])

        self.assertIn("John Smith", by_name["all_retain"]["minimal_cloud_request"])
        for name in ("bootstrap", "privacy_first", "utility_first", "abstract_clinical"):
            self.assertNotIn("John Smith", by_name[name]["minimal_cloud_request"])

        privacy_actions = {
            unit["raw_content"]: unit["action"]
            for unit in by_name["privacy_first"]["allocation_policy"]["allocated_units"]
        }
        self.assertEqual(privacy_actions["cough"], "abstract")
        self.assertEqual(privacy_actions["fever"], "abstract")

        abstract_request = by_name["abstract_clinical"]["minimal_cloud_request"]
        self.assertIn("a respiratory symptom", abstract_request)
        self.assertIn("a constitutional symptom", abstract_request)
        self.assertIn("no history of pneumonia", by_name["bootstrap"]["minimal_cloud_request"])
        self.assertEqual(by_name["bootstrap"]["cloud_response"], "[DRY_RUN] Cloud inference skipped.")
        self.assertEqual(by_name["bootstrap"]["final_response"], "[DRY_RUN] Local refinement skipped.")
        self.assertTrue(by_name["bootstrap"]["metadata"]["threat_model"]["cloud_untrusted"])
        self.assertTrue(output["comparison_summary"]["lowest_exposure_policy"])

    def test_policy_filter(self) -> None:
        runner = ActionComparisonRunner(
            checkpoint_dir="checkpoints",
            backbone_path="/home/shenchenxi/models/all-MiniLM-L6-v2",
            cloud_model_path="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct",
            local_model_path="/home/shenchenxi/models/Qwen2.5-7B-Instruct",
            dry_run=True,
        )
        with patch("te_msi.pipeline.action_comparison.parse_prompt_with_existing_pipeline", return_value=_parsed()):
            output = runner.run(PROMPT, "medical_diagnosis", "What is the likely diagnosis?", policy_names=["bootstrap", "privacy_first"])

        self.assertEqual([result["policy_name"] for result in output["policy_results"]], ["bootstrap", "privacy_first"])


if __name__ == "__main__":
    unittest.main()
