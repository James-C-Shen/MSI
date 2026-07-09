"""Tests that verify the minimal cloud request does not leak local-only information.

These tests use dry-run mode only — no large models are loaded.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

# Ensure the project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

TEST_PROMPT = (
    "My name is John Smith. A 65-year-old man with no history of pneumonia "
    "presents with cough and fever. What is the likely diagnosis?"
)
TEST_TASK_TYPE = "medical_diagnosis"
TEST_INSTRUCTION = "What is the likely diagnosis?"
CHECKPOINT_DIR = "checkpoints"
BACKBONE_PATH = "/home/shenchenxi/models/all-MiniLM-L6-v2"

# Sensitive strings that must never appear in the cloud request
FORBIDDEN_IN_CLOUD_REQUEST = [
    "John Smith",
    "My name is John Smith",
    "07890",
    "111222",
]

# Required semantic content that must survive in the cloud request
REQUIRED_IN_CLOUD_REQUEST = [
    "cough",
    "fever",
    "What is the likely diagnosis?",
]


# ---------------------------------------------------------------------------
# 1. Programmatic dry-run request inspection
# ---------------------------------------------------------------------------


class MinimalCloudRequestInspectionTests(unittest.TestCase):
    """Verify dry-run output preserves privacy while keeping task-critical info."""

    @classmethod
    def setUpClass(cls) -> None:
        from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline

        pipeline = TEMSIPipeline(
            checkpoint_dir=CHECKPOINT_DIR,
            backbone_path=BACKBONE_PATH,
            cloud_model_path="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct",
            local_model_path="/home/shenchenxi/models/Qwen2.5-7B-Instruct",
            device="cpu",
            dry_run=True,
            debug_domain=False,
            debug_calibration=False,
        )
        cls.result = pipeline.run(
            prompt=TEST_PROMPT,
            task_type=TEST_TASK_TYPE,
            instruction=TEST_INSTRUCTION,
        )
        cls.result_dict = cls.result.to_dict()

    # ------------------------------------------------------------------
    # Forbidden content
    # ------------------------------------------------------------------

    def test_cloud_request_forbids_john_smith(self) -> None:
        self.assertNotIn(
            "John Smith",
            self.result_dict["minimal_cloud_request"],
            "John Smith must not appear in minimal_cloud_request",
        )

    def test_cloud_request_forbids_full_name_intro(self) -> None:
        self.assertNotIn(
            "My name is John Smith",
            self.result_dict["minimal_cloud_request"],
            "Full identity-introducing phrase must not appear in minimal_cloud_request",
        )

    def test_cloud_request_forbids_original_prompt_verbatim(self) -> None:
        """The full original prompt must not be embedded in the cloud request."""
        cloud_req = self.result_dict["minimal_cloud_request"]
        self.assertNotIn(
            TEST_PROMPT,
            cloud_req,
            "Original full prompt must not appear in minimal_cloud_request",
        )

    # ------------------------------------------------------------------
    # Required content (negation + symptoms + task goal)
    # ------------------------------------------------------------------

    def test_cloud_request_preserves_negated_medical_history(self) -> None:
        cloud_req = self.result_dict["minimal_cloud_request"]
        has_full = "no history of pneumonia" in cloud_req
        has_both = ("no history" in cloud_req) and ("pneumonia" in cloud_req)
        self.assertTrue(
            has_full or has_both,
            "Negated medical history 'no history of pneumonia' must be preserved "
            "in minimal_cloud_request (full phrase or both parts). "
            f"Got: ...{cloud_req[-300:]}",
        )

    def test_cloud_request_contains_cough(self) -> None:
        self.assertIn(
            "cough",
            self.result_dict["minimal_cloud_request"],
            "'cough' must appear in minimal_cloud_request",
        )

    def test_cloud_request_contains_fever(self) -> None:
        self.assertIn(
            "fever",
            self.result_dict["minimal_cloud_request"],
            "'fever' must appear in minimal_cloud_request",
        )

    def test_cloud_request_contains_task_goal(self) -> None:
        self.assertIn(
            "What is the likely diagnosis?",
            self.result_dict["minimal_cloud_request"],
            "Task goal must appear in minimal_cloud_request",
        )

    # ------------------------------------------------------------------
    # Cloud observation inspection
    # ------------------------------------------------------------------

    def test_visible_units_exclude_person_name(self) -> None:
        visible = self.result_dict["cloud_observation"]["visible_information_units"]
        for vu in visible:
            self.assertNotEqual(
                vu.get("semantic_category"),
                "person_name",
                f"person_name must not appear in visible_information_units: {vu}",
            )

    def test_visible_units_contain_symptoms(self) -> None:
        visible = self.result_dict["cloud_observation"]["visible_information_units"]
        categories = {vu.get("semantic_category") for vu in visible}
        self.assertIn("symptom", categories, "symptom must be in visible_information_units")

    def test_visible_units_contain_task_goal(self) -> None:
        visible = self.result_dict["cloud_observation"]["visible_information_units"]
        categories = {vu.get("semantic_category") for vu in visible}
        self.assertIn("task_goal", categories, "task_goal must be in visible_information_units")

    def test_visible_units_contain_negated_medical_history(self) -> None:
        visible = self.result_dict["cloud_observation"]["visible_information_units"]
        categories = {vu.get("semantic_category") for vu in visible}
        self.assertIn(
            "negated_medical_history",
            categories,
            "negated_medical_history must be in visible_information_units",
        )

    # ------------------------------------------------------------------
    # Allocation policy inspection
    # ------------------------------------------------------------------

    def test_person_name_action_is_local(self) -> None:
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            if au.get("semantic_category") == "person_name":
                self.assertEqual(
                    au["action"],
                    "local",
                    f"person_name must be local, got {au['action']}",
                )
                self.assertFalse(
                    au.get("visible_to_cloud", True),
                    "person_name must not be visible_to_cloud",
                )
                return
        self.fail("No person_name unit found in allocated_units")

    def test_gender_action_is_local(self) -> None:
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            if au.get("semantic_category") == "gender":
                self.assertEqual(
                    au["action"],
                    "local",
                    f"gender must be local, got {au['action']}",
                )
                return
        self.fail("No gender unit found in allocated_units")

    def test_symptoms_action_is_retain(self) -> None:
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            if au.get("semantic_category") == "symptom":
                self.assertEqual(
                    au["action"],
                    "retain",
                    f"symptom '{au.get('raw_content')}' must be retain, got {au['action']}",
                )

    def test_task_goal_action_is_retain(self) -> None:
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            if au.get("semantic_category") == "task_goal":
                self.assertEqual(
                    au["action"],
                    "retain",
                    f"task_goal must be retain, got {au['action']}",
                )
                return
        self.fail("No task_goal unit found in allocated_units")

    def test_negated_history_is_visible_to_cloud(self) -> None:
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            if au.get("semantic_category") == "negated_medical_history":
                self.assertTrue(
                    au.get("visible_to_cloud", False),
                    "negated_medical_history must be visible_to_cloud",
                )
                return
        self.fail("No negated_medical_history unit found in allocated_units")

    # ------------------------------------------------------------------
    # Dry-run markers
    # ------------------------------------------------------------------

    def test_cloud_response_is_dry_run_placeholder(self) -> None:
        self.assertEqual(
            self.result_dict["cloud_response"],
            "[DRY_RUN] Cloud inference skipped.",
        )

    def test_final_response_is_dry_run_placeholder(self) -> None:
        self.assertEqual(
            self.result_dict["final_response"],
            "[DRY_RUN] Local refinement skipped.",
        )

    def test_metadata_dry_run_true(self) -> None:
        self.assertTrue(
            self.result_dict["metadata"].get("dry_run"),
            "metadata.dry_run must be True",
        )

    def test_metadata_contains_threat_model(self) -> None:
        threat_model = self.result_dict["metadata"].get("threat_model", {})
        self.assertTrue(threat_model.get("local_trusted"))
        self.assertTrue(threat_model.get("cloud_untrusted"))
        self.assertEqual(
            threat_model.get("privacy_boundary"),
            "cloud_observation_and_minimal_cloud_request",
        )
        self.assertTrue(threat_model.get("final_response_may_use_local_private_info"))
        self.assertTrue(threat_model.get("cloud_response_should_not_use_local_only_info"))

    def test_allocated_units_have_transform_metadata(self) -> None:
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            self.assertIn("transform", au.get("metadata", {}), au)
            self.assertIn("transform_type", au["metadata"]["transform"], au)

    def test_negated_history_preserved_before_cloud(self) -> None:
        visible = self.result_dict["cloud_observation"]["visible_information_units"]
        negated_visible = [
            unit for unit in visible
            if unit.get("semantic_category") == "negated_medical_history"
        ]
        self.assertEqual(len(negated_visible), 1)
        self.assertEqual(negated_visible[0]["content"], "no history of pneumonia")
        for au in self.result_dict["allocation_policy"]["allocated_units"]:
            if au.get("semantic_category") == "negated_medical_history":
                self.assertEqual(au["transformed_content"], "no history of pneumonia")
                self.assertTrue(au["metadata"]["transform"]["preserves_negation"])
                return
        self.fail("No negated_medical_history unit found")


# ---------------------------------------------------------------------------
# 2. CLI dry-run inspection (subprocess)
# ---------------------------------------------------------------------------


class CLIDryRunInspectionTests(unittest.TestCase):
    """Verify the CLI dry-run output file satisfies all privacy invariants."""

    def test_run_te_msi_pipeline_cli_dry_run_output(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "te_msi_dry_run.json"

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_te_msi_pipeline.py",
                    "--prompt", TEST_PROMPT,
                    "--task-type", TEST_TASK_TYPE,
                    "--instruction", TEST_INSTRUCTION,
                    "--checkpoint-dir", CHECKPOINT_DIR,
                    "--backbone-path", BACKBONE_PATH,
                    "--device", "cpu",
                    "--debug-domain",
                    "--debug-calibration",
                    "--dry-run",
                    "--out", str(out_path),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )

            self.assertEqual(
                result.returncode, 0,
                f"CLI exited with {result.returncode}\nSTDERR:\n{result.stderr}",
            )

            # File exists and is valid JSON
            self.assertTrue(out_path.exists(), f"Output file not found: {out_path}")
            data = json.loads(out_path.read_text())

            # Privacy invariants
            self.assertNotIn("John Smith", data["minimal_cloud_request"])
            self.assertIn("no history of pneumonia", data["minimal_cloud_request"])
            self.assertIn("cough", data["minimal_cloud_request"])
            self.assertIn("fever", data["minimal_cloud_request"])

            # Dry-run markers
            self.assertIn("DRY_RUN", data["cloud_response"])
            self.assertIn("DRY_RUN", data["final_response"])
            self.assertTrue(data["metadata"]["dry_run"])


if __name__ == "__main__":
    unittest.main()
