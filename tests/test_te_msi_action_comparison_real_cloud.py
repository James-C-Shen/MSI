"""Opt-in real cloud-only integration tests for action comparison.

Run on the server with::

    RUN_TEMSI_REAL_MODELS=1 pytest -q \
      tests/test_te_msi_action_comparison_real_cloud.py -m integration -s
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:  # Keep unittest discovery usable in lightweight environments.
    class _FallbackMark:
        @staticmethod
        def integration(target):
            return target

        requires_api = integration
        requires_model = integration
        gpu = integration

    class _FallbackPytest:
        mark = _FallbackMark()

    pytest = _FallbackPytest()

from te_msi.pipeline.action_comparison import ActionComparisonRunner, get_cloud_boundary_text


PROMPT = (
    "My name is John Smith. A 65-year-old man with no history of pneumonia "
    "presents with cough and fever. What is the likely diagnosis?"
)
INSTRUCTION = "What is the likely diagnosis?"
DEFAULT_POLICIES = ["bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"]
PROTECTED_POLICIES = {"bootstrap", "privacy_first", "utility_first", "abstract_clinical"}
TASK_SIGNALS = ("pneumonia", "respiratory", "infection", "diagnosis", "uncertainty", "examination", "x-ray")


def _selected_policies() -> list[str]:
    value = os.environ.get("TEMSI_COMPARISON_POLICIES")
    if not value:
        return DEFAULT_POLICIES
    return [item.strip() for item in value.split(",") if item.strip()]


def _require_real_paths() -> tuple[Path, Path, Path]:
    if os.environ.get("RUN_TEMSI_REAL_MODELS") != "1":
        raise unittest.SkipTest("Set RUN_TEMSI_REAL_MODELS=1 to run real model integration tests")

    cloud_model = Path(os.environ.get("TEMSI_CLOUD_MODEL_PATH", "/home/shenchenxi/models/Meta-Llama-3-8B-Instruct"))
    backbone = Path(os.environ.get("TEMSI_BACKBONE_PATH", "/home/shenchenxi/models/all-MiniLM-L6-v2"))
    checkpoint_dir = Path(os.environ.get("TEMSI_CHECKPOINT_DIR", "checkpoints"))
    required = {
        "cloud model": cloud_model,
        "backbone": backbone,
        "medical dependency checkpoint": checkpoint_dir / "medical" / "best_model.pt",
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise unittest.SkipTest("Required real-model paths are missing: " + "; ".join(missing))
    try:
        import torch
    except ImportError as exc:
        raise unittest.SkipTest("PyTorch is unavailable") from exc
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA is unavailable")
    return cloud_model, backbone, checkpoint_dir


@pytest.mark.integration
@pytest.mark.requires_api
@pytest.mark.requires_model
@pytest.mark.gpu
class ActionComparisonRealCloudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cloud_model, backbone, checkpoint_dir = _require_real_paths()
        policies = _selected_policies()
        runner = ActionComparisonRunner(
            checkpoint_dir=str(checkpoint_dir),
            backbone_path=str(backbone),
            cloud_model_path=str(cloud_model),
            local_model_path="",
            device="cuda",
            torch_dtype="bf16",
            dry_run=False,
            run_cloud=True,
            skip_local_refine=True,
        )
        cls.output = runner.run(
            prompt=PROMPT,
            task_type="medical_diagnosis",
            instruction=INSTRUCTION,
            policy_names=policies,
        )

    def test_real_cloud_responses_are_nonempty_and_task_relevant(self) -> None:
        by_name = {result["policy_name"]: result for result in self.output["policy_results"]}
        for policy_name, result in by_name.items():
            response = str(result["cloud_response"])
            self.assertTrue(response.strip(), policy_name)
            self.assertNotEqual(response, "[DRY_RUN] Cloud inference skipped.", policy_name)
            self.assertTrue(any(signal in response.lower() for signal in TASK_SIGNALS), (policy_name, response))

    def test_real_cloud_protected_responses_hide_identity(self) -> None:
        for result in self.output["policy_results"]:
            if result["policy_name"] in PROTECTED_POLICIES:
                self.assertNotIn("John Smith", get_cloud_boundary_text(result), result["policy_name"])

    def test_real_comparison_is_cloud_only(self) -> None:
        self.assertTrue(self.output["metadata"]["skip_local_refine"])
        for result in self.output["policy_results"]:
            self.assertEqual(result["final_response"], result["cloud_response"], result["policy_name"])

    def test_real_comparison_loads_and_reuses_only_cloud_model(self) -> None:
        loading = self.output["metadata"]["model_loading"]
        expected_calls = len(self.output["policy_results"])
        self.assertTrue(loading["cloud_model_loaded"])
        self.assertFalse(loading["local_model_loaded"])
        self.assertEqual(loading["cloud_client_instances"], 1)
        self.assertEqual(loading["cloud_generate_calls"], expected_calls)
        self.assertEqual(loading["cloud_model_reused_across_policies"], expected_calls > 1)


if __name__ == "__main__":
    unittest.main()
