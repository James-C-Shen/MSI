"""Tests for TE-MSI output inspection under the cloud-boundary threat model."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _base_output() -> dict:
    return {
        "task": {"task_type": "medical_diagnosis"},
        "information_units": [
            {"id": "I1", "raw_content": "John Smith", "semantic_category": "person_name"},
        ],
        "allocation_policy": {
            "allocated_units": [
                {
                    "unit_id": "I1",
                    "raw_content": "John Smith",
                    "semantic_category": "person_name",
                    "action": "local",
                }
            ]
        },
        "cloud_observation": {
            "visible_information_units": [
                {
                    "id": "I2",
                    "semantic_category": "symptom",
                    "content": "cough",
                    "action": "retain",
                }
            ]
        },
        "minimal_cloud_request": "Visible information:\n1. [symptom] cough",
        "cloud_response": "Likely diagnosis based on cough.",
        "final_response": "John Smith may have a respiratory condition.",
        "metadata": {
            "dry_run": False,
            "skip_local_refine": False,
            "threat_model": {
                "local_trusted": True,
                "cloud_untrusted": True,
                "privacy_boundary": "cloud_observation_and_minimal_cloud_request",
                "final_response_may_use_local_private_info": True,
                "cloud_response_should_not_use_local_only_info": True,
            },
        },
    }


def _run_inspect(data: dict, *args: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "te_msi.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "scripts/inspect_te_msi_output.py", str(path), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )


class InspectPrivacyBoundaryTests(unittest.TestCase):
    def test_forbid_sensitive_string_ignores_local_final_response_by_default(self) -> None:
        result = _run_inspect(_base_output(), "--expect-real", "--forbid-sensitive-string", "John Smith")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Checking cloud privacy boundary only", result.stdout)

    def test_forbid_sensitive_string_checks_cloud_response_for_real_outputs(self) -> None:
        data = _base_output()
        data["cloud_response"] = "John Smith is likely to have bronchitis."

        result = _run_inspect(data, "--expect-real", "--forbid-sensitive-string", "John Smith")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cloud_response", result.stderr)

    def test_final_response_privacy_check_is_opt_in(self) -> None:
        result = _run_inspect(
            _base_output(),
            "--expect-real",
            "--forbid-sensitive-string",
            "John Smith",
            "--check-final-response-privacy",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("final_response", result.stderr)


if __name__ == "__main__":
    unittest.main()
