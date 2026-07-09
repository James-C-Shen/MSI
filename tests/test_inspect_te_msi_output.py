"""CLI tests for TE-MSI output inspection semantics."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _output_with_negated_history(visible_content: str = "no history of pneumonia") -> dict:
    return {
        "task": {"task_type": "medical_diagnosis"},
        "prompt": "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough.",
        "information_units": [
            {"id": "I1", "raw_content": "John Smith", "semantic_category": "person_name"},
            {"id": "I4", "raw_content": "no history of pneumonia", "semantic_category": "negated_medical_history"},
        ],
        "allocation_policy": {
            "allocated_units": [
                {
                    "unit_id": "I1",
                    "raw_content": "John Smith",
                    "semantic_category": "person_name",
                    "action": "local",
                    "transformed_content": None,
                    "visible_to_cloud": False,
                    "metadata": {"transform": {"transform_type": "local"}},
                },
                {
                    "unit_id": "I4",
                    "raw_content": "no history of pneumonia",
                    "semantic_category": "negated_medical_history",
                    "action": "obfuscate",
                    "transformed_content": visible_content,
                    "visible_to_cloud": True,
                    "metadata": {
                        "transform": {
                            "transform_type": "obfuscate",
                            "strategy": "preserve_negated_phrase_for_safety",
                            "preserves_negation": True,
                        }
                    },
                },
            ]
        },
        "cloud_observation": {
            "visible_information_units": [
                {
                    "id": "I4",
                    "semantic_category": "negated_medical_history",
                    "content": visible_content,
                    "action": "obfuscate",
                }
            ]
        },
        "minimal_cloud_request": f"Visible information:\n1. [negated_medical_history] {visible_content}",
        "cloud_response": "[DRY_RUN] Cloud inference skipped.",
        "final_response": "[DRY_RUN] Local refinement skipped.",
        "metadata": {"dry_run": True, "skip_local_refine": False},
    }


def _run_inspect(data: dict, *args: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "output.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "scripts/inspect_te_msi_output.py", str(path), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )


class InspectTEMSIOutputTests(unittest.TestCase):
    def test_require_string_checks_cloud_boundary_not_local_raw_content(self) -> None:
        data = _output_with_negated_history("clinical history withheld")

        result = _run_inspect(
            data,
            "--expect-dry-run",
            "--require-string",
            "no history of pneumonia",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cloud boundary", result.stderr)

    def test_require_anywhere_string_preserves_debug_full_json_behavior(self) -> None:
        data = _output_with_negated_history("clinical history withheld")

        result = _run_inspect(
            data,
            "--expect-dry-run",
            "--require-anywhere-string",
            "no history of pneumonia",
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_require_cloud_boundary_and_negated_history_preserved(self) -> None:
        result = _run_inspect(
            _output_with_negated_history(),
            "--expect-dry-run",
            "--forbid-sensitive-string",
            "John Smith",
            "--require-string",
            "no history of pneumonia",
            "--require-minimal-request-string",
            "no history of pneumonia",
            "--require-cloud-observation-string",
            "no history of pneumonia",
            "--forbid-cloud-string",
            "[obfuscated negated_medical_history]",
            "--require-negated-history-preserved",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Required string present in cloud boundary", result.stdout)
        self.assertIn("negated_medical_history preserved before cloud", result.stdout)

    def test_require_negated_history_preserved_rejects_placeholder(self) -> None:
        result = _run_inspect(
            _output_with_negated_history("[obfuscated negated_medical_history]"),
            "--expect-dry-run",
            "--require-negated-history-preserved",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not preserve negation", result.stderr)


if __name__ == "__main__":
    unittest.main()
