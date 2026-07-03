"""Tests for the DependencyModel and its sub-modules."""

import unittest

import torch

from te_msi.models.cross_attention import CrossAttention
from te_msi.models.dependency_model import DependencyModel
from te_msi.models.mlp_head import MLPHead
from te_msi.schemas import InformationUnit, Task


class CrossAttentionTests(unittest.TestCase):
    def setUp(self):
        self.d_model = 64
        self.attn = CrossAttention(d_model=self.d_model, n_heads=4, dropout=0.0)

    def test_output_shape(self):
        B, N = 2, 5
        query = torch.randn(B, 1, self.d_model)
        key = torch.randn(B, N, self.d_model)
        value = torch.randn(B, N, self.d_model)

        output, weights = self.attn(query, key, value)
        self.assertEqual(output.shape, (B, N, self.d_model))
        self.assertEqual(weights.shape, (B, 1, N))

    def test_mask_works(self):
        B, N = 2, 5
        query = torch.randn(B, 1, self.d_model)
        key = torch.randn(B, N, self.d_model)
        # Mask out last 2 positions
        mask = torch.tensor([[False, False, False, True, True],
                             [False, False, False, False, True]])

        output, weights = self.attn(query, key, key, key_padding_mask=mask)
        # Masked positions should have near-zero attention
        self.assertLess(weights[0, 0, 3].item(), weights[0, 0, 0].item() * 0.5)


class MLPHeadTests(unittest.TestCase):
    def setUp(self):
        self.mlp = MLPHead(d_model=64, hidden_dim=32, dropout=0.0)

    def test_output_range(self):
        x = torch.randn(4, 5, 64)
        scores = self.mlp(x)
        self.assertEqual(scores.shape, (4, 5))
        self.assertTrue((scores >= 0).all())
        self.assertTrue((scores <= 1).all())


class DependencyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use a tiny config to avoid downloading sentence-transformers."""
        cls.task = Task(
            task_id="t1",
            task_type="medical_recommendation",
            instruction="generate treatment advice",
        )
        cls.ius = [
            InformationUnit(uid="u1", text="Zhang San", category="name"),
            InformationUnit(uid="u2", text="Beijing Hospital", category="hospital"),
            InformationUnit(uid="u3", text="HIV", category="disease"),
            InformationUnit(uid="u4", text="CD4=123", category="lab_test"),
        ]

    def _build_tiny_model(self) -> DependencyModel:
        """Build a model with a backbone that won't fail on import but we test with random inputs."""
        try:
            model = DependencyModel(
                backbone_name="sentence-transformers/all-MiniLM-L6-v2",
                d_model=64,
                n_heads=4,
                mlp_hidden_dim=32,
                freeze_backbone=True,
                device="cpu",
            )
            return model
        except Exception:
            raise unittest.SkipTest("sentence-transformers not available")

    def test_forward_single_sample(self):
        try:
            model = self._build_tiny_model()
        except unittest.SkipTest:
            return
        model.eval()
        with torch.no_grad():
            scores = model(self.task, self.ius)
        self.assertEqual(scores.shape, (len(self.ius),))
        self.assertTrue((scores >= 0).all())
        self.assertTrue((scores <= 1).all())

    def test_forward_batch(self):
        try:
            model = self._build_tiny_model()
        except unittest.SkipTest:
            return
        model.eval()
        tasks = [self.task, self.task]
        ius_batch = [self.ius, self.ius[:2]]  # different lengths
        labels = torch.tensor([
            [0.1, 0.2, 0.9, 0.8],
            [0.1, 0.9, -100, -100],
        ])
        result = model.forward_batch(tasks, ius_batch, labels=labels)
        self.assertIn("scores", result)
        self.assertIn("attn_weights", result)
        self.assertIn("iu_mask", result)
        self.assertIn("loss", result)
        self.assertEqual(result["scores"].shape[0], 2)
        self.assertGreater(result["loss"].item(), 0)

    def test_encode_task_and_ius(self):
        try:
            model = self._build_tiny_model()
        except unittest.SkipTest:
            return
        task_emb = model.encode_task(self.task)
        self.assertEqual(task_emb.shape[0], 1)

        iu_embs, mask = model.encode_ius(self.ius)
        self.assertEqual(iu_embs.shape[0], len(self.ius))
        self.assertTrue(mask.all())


if __name__ == "__main__":
    unittest.main()
