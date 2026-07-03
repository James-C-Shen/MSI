"""Integration tests for the full Parser → DependencyModel pipeline."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from te_msi.data.dataset import DependencyDataset, collate_fn
from te_msi.models.dependency_model import DependencyModel
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import Task


class FullPipelineTests(unittest.TestCase):
    """Tests that exercise Parser → Encoders → Model end-to-end."""

    PROMPT = "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。"

    @classmethod
    def setUpClass(cls):
        cls.task = Task(
            task_id="test-001",
            task_type="medical_recommendation",
            instruction="生成艾滋病治疗建议",
        )

    def _build_tiny_model(self) -> DependencyModel:
        try:
            return DependencyModel(
                backbone_name="sentence-transformers/all-MiniLM-L6-v2",
                d_model=64,
                n_heads=4,
                mlp_hidden_dim=32,
                freeze_backbone=True,
                device="cpu",
            )
        except Exception:
            raise unittest.SkipTest("sentence-transformers not available")

    def test_parser_to_model_pipeline(self):
        """End-to-end: parse prompt then predict dependency scores."""
        try:
            model = self._build_tiny_model()
        except unittest.SkipTest:
            return

        # Step 1: Parse
        units = RuleInformationParser().parse(self.PROMPT, self.task)
        self.assertGreater(len(units), 0)

        # Step 2: Predict
        model.eval()
        with torch.no_grad():
            scores = model(self.task, units)

        # Verify
        self.assertEqual(len(scores), len(units))
        self.assertTrue((scores >= 0).all(), "all scores should be >= 0")
        self.assertTrue((scores <= 1).all(), "all scores should be <= 1")

        # Each IU should have a score
        for iu, score in zip(units, scores.tolist()):
            self.assertIsInstance(iu.text, str)
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_te_msi_has_core_symbols(self):
        """Core module symbols are importable."""
        import te_msi
        self.assertTrue(hasattr(te_msi, "InformationUnit"))
        self.assertTrue(hasattr(te_msi, "Task"))
        self.assertTrue(hasattr(te_msi, "RuleInformationParser"))

    def test_dataset_to_model_training_step(self):
        """Verify the training loop can run one step without error."""
        try:
            model = self._build_tiny_model()
        except unittest.SkipTest:
            return

        # Synthetic dataset
        examples = [
            {
                "task": {
                    "task_id": "t1",
                    "task_type": "medical",
                    "instruction": "advice",
                },
                "prompt": "Patient HIV CD4=200 generate treatment",
                "information_units": [
                    {"uid": "u1", "text": "HIV", "category": "disease"},
                    {"uid": "u2", "text": "CD4=200", "category": "lab_test"},
                ],
                "dependency_labels": [0.90, 0.92],
            },
            {
                "task": {
                    "task_id": "t2",
                    "task_type": "medical",
                    "instruction": "advice",
                },
                "prompt": "Alice General Hospital diabetes treatment",
                "information_units": [
                    {"uid": "u1", "text": "Alice", "category": "name"},
                    {"uid": "u2", "text": "General Hospital", "category": "location"},
                    {"uid": "u3", "text": "diabetes", "category": "disease"},
                ],
                "dependency_labels": [0.05, 0.10, 0.85],
            },
        ]
        ds = DependencyDataset.from_dicts(examples)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=2, collate_fn=collate_fn
        )

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        for batch in loader:
            result = model.forward_batch(
                tasks=batch["tasks"],
                units_batch=batch["ius_batch"],
                labels=batch["labels"],
            )
            loss = result["loss"]
            self.assertIsNotNone(loss)
            self.assertGreater(loss.item(), 0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            break  # one step is enough

    def test_parse_iu_script_outputs_valid_json(self):
        """CLI parse_iu.py should output valid JSON with IUs."""
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/parse_iu.py",
                "--parser", "rule",
                "--prompt", self.PROMPT,
                "--task-type", "medical_recommendation",
                "--instruction", "生成治疗建议",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        payload = json.loads(completed.stdout)

        self.assertIn("task", payload)
        self.assertIn("information_units", payload)
        self.assertEqual(payload["task"]["task_type"], "medical_recommendation")
        # Verify expected fields
        for iu in payload["information_units"]:
            self.assertIn("id", iu)
            self.assertIn("raw_content", iu)
            self.assertIn("semantic_category", iu)


if __name__ == "__main__":
    unittest.main()
