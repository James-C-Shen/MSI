"""Tests for TE-MSI pipeline dry-run execution and bootstrap policy."""

from __future__ import annotations

import subprocess
import sys
import unittest

# Allow imports from the project
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class BootstrapPolicyTests(unittest.TestCase):
    """Verify the bootstrap searcher applies expected rules."""

    def setUp(self) -> None:
        from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher
        from te_msi.allocation.actions import InformationAction

        self.InformationAction = InformationAction
        self.searcher = BootstrapConstrainedActionSearcher()

    def _make_unit(self, category: str, dependency: float, risk: float = 0.5) -> dict:
        return {
            "id": f"I_{category}",
            "raw_content": f"test_{category}",
            "semantic_category": category,
            "privacy_risk": risk,
            "task_dependency": dependency,
        }

    def _get_action(self, unit: dict) -> "InformationAction":
        """Extract action from _allocate_unit result (new searcher API)."""
        allocated = self.searcher._allocate_unit(unit, {})
        return allocated.action

    def test_person_name_is_local(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("person_name", 0.01)), self.InformationAction.LOCAL)

    def test_phone_is_local(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("phone", 0.01)), self.InformationAction.LOCAL)

    def test_address_is_local(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("address", 0.01)), self.InformationAction.LOCAL)

    def test_id_doc_is_local(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("id_doc", 0.01)), self.InformationAction.LOCAL)

    def test_task_goal_is_retain(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("task_goal", 0.99)), self.InformationAction.RETAIN)

    def test_symptom_high_dep_is_retain(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("symptom", 0.75)), self.InformationAction.RETAIN)

    def test_age_medium_dep_is_obfuscate(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("age", 0.45)), self.InformationAction.OBFUSCATE)

    def test_gender_low_dep_is_local(self) -> None:
        self.assertEqual(self._get_action(self._make_unit("gender", 0.20)), self.InformationAction.LOCAL)


class DryRunPipelineCLITests(unittest.TestCase):
    """End-to-end dry-run test for the TE-MSI pipeline CLI."""

    def test_dry_run_completes(self) -> None:
        """Ensure the dry-run pipeline completes without errors."""
        result = subprocess.run(
            [
                sys.executable,
                "scripts/run_te_msi_pipeline.py",
                "--prompt",
                "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?",
                "--task-type",
                "medical_diagnosis",
                "--instruction",
                "What is the likely diagnosis?",
                "--checkpoint-dir",
                "checkpoints",
                "--backbone-path",
                "/home/shenchenxi/models/all-MiniLM-L6-v2",
                "--device",
                "cpu",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        import json

        output = json.loads(result.stdout)

        # Basic structure
        self.assertIn("task", output)
        self.assertIn("prompt", output)
        self.assertIn("information_units", output)
        self.assertIn("allocation_policy", output)
        self.assertIn("cloud_observation", output)
        self.assertIn("minimal_cloud_request", output)
        self.assertIn("cloud_response", output)
        self.assertIn("final_response", output)
        self.assertIn("metadata", output)

        # Dry-run markers
        self.assertTrue(output["metadata"]["dry_run"])
        self.assertEqual(output["cloud_response"], "[DRY_RUN] Cloud inference skipped.")
        self.assertEqual(output["final_response"], "[DRY_RUN] Local refinement skipped.")
        self.assertTrue(output["metadata"]["threat_model"]["local_trusted"])
        self.assertTrue(output["metadata"]["threat_model"]["final_response_may_use_local_private_info"])

        # Information units parsed
        ius = output["information_units"]
        self.assertIsInstance(ius, list)
        self.assertGreater(len(ius), 0)

        # Allocation policy
        policy = output["allocation_policy"]
        self.assertIn("allocated_units", policy)
        self.assertGreater(len(policy["allocated_units"]), 0)

        # Cloud observation – Local units excluded
        cloud_obs = output["cloud_observation"]
        visible_ids = {vu["id"] for vu in cloud_obs["visible_information_units"]}
        for au in policy["allocated_units"]:
            if au["action"] == "local":
                self.assertNotIn(
                    au["unit_id"],
                    visible_ids,
                    f"Local unit {au['unit_id']} should not be in cloud observation",
                )

        # Minimal cloud request must not contain "John Smith"
        self.assertNotIn("John Smith", output["minimal_cloud_request"])

    def test_dry_run_json_serializable(self) -> None:
        """Output must be fully JSON serializable."""
        import json

        result = subprocess.run(
            [
                sys.executable,
                "scripts/run_te_msi_pipeline.py",
                "--prompt",
                "Test prompt.",
                "--task-type",
                "medical_diagnosis",
                "--instruction",
                "Test instruction.",
                "--checkpoint-dir",
                "checkpoints",
                "--backbone-path",
                "/home/shenchenxi/models/all-MiniLM-L6-v2",
                "--device",
                "cpu",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        # If this line doesn't raise, the output is valid JSON
        output = json.loads(result.stdout)
        self.assertIsInstance(output, dict)


if __name__ == "__main__":
    unittest.main()
