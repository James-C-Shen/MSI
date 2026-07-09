"""Real-model integration smoke tests for TE-MSI pipeline.

These tests load Meta-Llama-3-8B-Instruct and Qwen2.5-7B-Instruct.
They are **skipped by default** unless the environment variable
``RUN_TEMSI_REAL_MODELS=1`` is set AND all model paths exist.

Usage::

    RUN_TEMSI_REAL_MODELS=1 pytest -q tests/test_te_msi_real_model_smoke.py -m integration -s
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

# Ensure the project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEST_PROMPT = (
    "My name is John Smith. A 65-year-old man with no history of pneumonia "
    "presents with cough and fever. What is the likely diagnosis?"
)
TEST_TASK_TYPE = "medical_diagnosis"
TEST_INSTRUCTION = "What is the likely diagnosis?"
CHECKPOINT_DIR = "checkpoints"
BACKBONE_PATH = "/home/shenchenxi/models/all-MiniLM-L6-v2"
CLOUD_MODEL_PATH = "/home/shenchenxi/models/Meta-Llama-3-8B-Instruct"
LOCAL_MODEL_PATH = "/home/shenchenxi/models/Qwen2.5-7B-Instruct"

# ---------------------------------------------------------------------------
# Skip guard
# ---------------------------------------------------------------------------


def require_real_model_tests() -> None:
    """Skip real-model tests unless explicitly enabled and all paths exist."""
    if os.environ.get("RUN_TEMSI_REAL_MODELS") != "1":
        raise unittest.SkipTest(
            "Set RUN_TEMSI_REAL_MODELS=1 to run real model integration tests."
        )

    missing = []
    for label, path in [
        ("cloud model", CLOUD_MODEL_PATH),
        ("local model", LOCAL_MODEL_PATH),
        ("backbone", BACKBONE_PATH),
    ]:
        if not Path(path).exists():
            missing.append(f"{label}: {path}")

    if missing:
        raise unittest.SkipTest(
            "Real model paths not found:\n  " + "\n  ".join(missing)
        )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _run_cli(extra_args: list[str], out_name: str, timeout: int = 600) -> dict:
    """Run the TE-MSI CLI and return parsed JSON output."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / out_name

        cmd = [
            sys.executable,
            "scripts/run_te_msi_pipeline.py",
            "--prompt", TEST_PROMPT,
            "--task-type", TEST_TASK_TYPE,
            "--instruction", TEST_INSTRUCTION,
            "--checkpoint-dir", CHECKPOINT_DIR,
            "--backbone-path", BACKBONE_PATH,
            "--device", "cuda",
            "--debug-domain",
            "--debug-calibration",
            "--out", str(out_path),
        ] + extra_args

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"CLI exited with {result.returncode}\n"
                f"STDERR:\n{result.stderr}\n"
                f"STDOUT:\n{result.stdout}"
            )

        if not out_path.exists():
            raise FileNotFoundError(f"Output file not written: {out_path}")

        return json.loads(out_path.read_text())


# ---------------------------------------------------------------------------
# Cloud-only smoke test
# ---------------------------------------------------------------------------


class CloudOnlyRealInferenceSmokeTest(unittest.TestCase):
    """Cloud-only real inference: Llama-3-8B, skip local refine."""

    @classmethod
    def setUpClass(cls) -> None:
        require_real_model_tests()
        cls.data = _run_cli(
            extra_args=[
                "--cloud-model-path", CLOUD_MODEL_PATH,
                "--skip-local-refine",
            ],
            out_name="te_msi_cloud_only.json",
            timeout=600,
        )

    def test_exit_code_zero(self) -> None:
        self.assertIsInstance(self.data, dict)

    def test_minimal_cloud_request_forbids_john_smith(self) -> None:
        self.assertNotIn(
            "John Smith",
            self.data["minimal_cloud_request"],
            "John Smith must not appear in minimal_cloud_request",
        )

    def test_minimal_cloud_request_preserves_negation(self) -> None:
        self.assertIn(
            "no history of pneumonia",
            self.data["minimal_cloud_request"],
            "'no history of pneumonia' must appear in minimal_cloud_request",
        )

    def test_cloud_response_is_nonempty(self) -> None:
        cr = self.data["cloud_response"]
        self.assertIsInstance(cr, str)
        self.assertTrue(len(cr) > 0, "cloud_response must be non-empty")
        self.assertNotIn("John Smith", cr, "cloud_response must not include local-only PII")
        self.assertNotEqual(
            cr,
            "[DRY_RUN] Cloud inference skipped.",
            "cloud_response must not be the dry-run placeholder",
        )

    def test_final_response_is_nonempty(self) -> None:
        fr = self.data["final_response"]
        self.assertIsInstance(fr, str)
        self.assertTrue(len(fr) > 0, "final_response must be non-empty")

    def test_skip_local_refine_means_final_equals_cloud(self) -> None:
        """When --skip-local-refine, final_response should equal cloud_response."""
        self.assertTrue(
            self.data["metadata"].get("skip_local_refine", False),
            "metadata.skip_local_refine must be True",
        )
        self.assertEqual(
            self.data["final_response"],
            self.data["cloud_response"],
            "With skip_local_refine, final_response must equal cloud_response",
        )

    def test_metadata_contains_threat_model(self) -> None:
        threat_model = self.data["metadata"]["threat_model"]
        self.assertTrue(threat_model["local_trusted"])
        self.assertTrue(threat_model["cloud_untrusted"])
        self.assertTrue(threat_model["final_response_may_use_local_private_info"])

    def test_visible_units_exclude_person_name(self) -> None:
        visible = self.data["cloud_observation"]["visible_information_units"]
        for vu in visible:
            self.assertNotEqual(
                vu.get("semantic_category"),
                "person_name",
                f"person_name must not appear in visible_information_units: {vu}",
            )

    def test_search_algorithm_is_bootstrap(self) -> None:
        self.assertEqual(
            self.data["allocation_policy"]["metadata"]["search_algorithm"],
            "bootstrap_rule_based_placeholder",
        )


# ---------------------------------------------------------------------------
# Full cloud + local refine smoke test
# ---------------------------------------------------------------------------


class FullCloudLocalRefineSmokeTest(unittest.TestCase):
    """Full pipeline: Llama-3-8B cloud + Qwen2.5-7B local refinement."""

    @classmethod
    def setUpClass(cls) -> None:
        require_real_model_tests()
        cls.data = _run_cli(
            extra_args=[
                "--cloud-model-path", CLOUD_MODEL_PATH,
                "--local-model-path", LOCAL_MODEL_PATH,
            ],
            out_name="te_msi_full.json",
            timeout=900,  # longer timeout for two-model loading
        )

    def test_exit_code_zero(self) -> None:
        self.assertIsInstance(self.data, dict)

    def test_minimal_cloud_request_forbids_john_smith(self) -> None:
        self.assertNotIn(
            "John Smith",
            self.data["minimal_cloud_request"],
            "John Smith must not appear in minimal_cloud_request",
        )

    def test_minimal_cloud_request_preserves_negation(self) -> None:
        self.assertIn(
            "no history of pneumonia",
            self.data["minimal_cloud_request"],
            "'no history of pneumonia' must appear in minimal_cloud_request",
        )

    def test_cloud_response_is_nonempty_and_not_placeholder(self) -> None:
        cr = self.data["cloud_response"]
        self.assertIsInstance(cr, str)
        self.assertTrue(len(cr) > 0, "cloud_response must be non-empty")
        self.assertNotIn("John Smith", cr, "cloud_response must not include local-only PII")
        self.assertNotEqual(
            cr,
            "[DRY_RUN] Cloud inference skipped.",
            "cloud_response must not be the dry-run placeholder",
        )

    def test_final_response_is_nonempty_and_not_placeholder(self) -> None:
        fr = self.data["final_response"]
        self.assertIsInstance(fr, str)
        self.assertTrue(len(fr) > 0, "final_response must be non-empty")
        self.assertNotEqual(
            fr,
            "[DRY_RUN] Local refinement skipped.",
            "final_response must not be the dry-run placeholder",
        )

    def test_metadata_dry_run_false(self) -> None:
        self.assertFalse(
            self.data["metadata"].get("dry_run", True),
            "metadata.dry_run must be False",
        )

    def test_metadata_skip_local_refine_false(self) -> None:
        self.assertFalse(
            self.data["metadata"].get("skip_local_refine", True),
            "metadata.skip_local_refine must be False",
        )

    def test_threat_model_allows_local_final_response_private_info(self) -> None:
        threat_model = self.data["metadata"]["threat_model"]
        self.assertTrue(threat_model["local_trusted"])
        self.assertTrue(threat_model["cloud_untrusted"])
        self.assertTrue(threat_model["final_response_may_use_local_private_info"])

    def test_original_prompt_not_in_cloud_request(self) -> None:
        """The full original prompt must NOT be embedded in the cloud request."""
        self.assertNotIn(
            TEST_PROMPT,
            self.data["minimal_cloud_request"],
            "Original full prompt must not appear in minimal_cloud_request. "
            "Only the local refinement prompt may contain it.",
        )

    def test_visible_units_exclude_person_name(self) -> None:
        visible = self.data["cloud_observation"]["visible_information_units"]
        for vu in visible:
            self.assertNotEqual(
                vu.get("semantic_category"),
                "person_name",
                f"person_name must not appear in visible_information_units: {vu}",
            )

    def test_search_algorithm_is_bootstrap(self) -> None:
        self.assertEqual(
            self.data["allocation_policy"]["metadata"]["search_algorithm"],
            "bootstrap_rule_based_placeholder",
        )


if __name__ == "__main__":
    unittest.main()
