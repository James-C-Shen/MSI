"""Tests for data loading and dataset classes."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from te_msi.data.dataset import DatasetRecord, DependencyDataset, collate_fn
from te_msi.schemas import InformationUnit, Task


class DependencyDatasetTests(unittest.TestCase):
    def setUp(self):
        self.task = Task(
            task_id="t1",
            task_type="medical",
            instruction="generate treatment advice",
        )
        self.ius = [
            InformationUnit(uid="u1", text="张三", category="姓名"),
            InformationUnit(uid="u2", text="HIV", category="疾病"),
            InformationUnit(uid="u3", text="CD4=123", category="指标"),
        ]
        self.labels = [0.05, 0.90, 0.88]

    def test_dataset_record_mismatch_raises(self):
        with self.assertRaises(ValueError):
            DatasetRecord(
                task=self.task,
                prompt="test",
                information_units=self.ius,
                dependency_labels=[0.5],  # wrong length
            )

    def test_from_dicts(self):
        examples = [{
            "task": {
                "task_id": "t1",
                "task_type": "medical",
                "instruction": "advice",
            },
            "prompt": "test prompt",
            "information_units": [
                {"uid": "u1", "text": "HIV", "category": "disease"},
            ],
            "dependency_labels": [0.9],
        }]
        ds = DependencyDataset.from_dicts(examples)
        self.assertEqual(len(ds), 1)

        item = ds[0]
        self.assertIsInstance(item["task"], Task)
        self.assertEqual(len(item["ius"]), 1)
        self.assertTrue(torch.allclose(item["labels"], torch.tensor([0.9])))

    def test_from_jsonl(self):
        data = {
            "task": {
                "task_id": "t42",
                "task_type": "summarization",
                "instruction": "summarize the clinical notes",
                "domain": "medical",
            },
            "prompt": "Patient presents with hypertension...",
            "information_units": [
                {"uid": "u1", "text": "hypertension", "category": "disease"},
                {"uid": "u2", "text": "lisinopril 10mg", "category": "medication"},
            ],
            "dependency_labels": [0.92, 0.87],
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
            tmp_path = f.name

        try:
            ds = DependencyDataset.from_jsonl(tmp_path)
            self.assertEqual(len(ds), 1)
            item = ds[0]
            self.assertEqual(item["task"].task_id, "t42")
            self.assertEqual(len(item["ius"]), 2)
            self.assertEqual(item["ius"][1].text, "lisinopril 10mg")
            self.assertTrue(torch.allclose(item["labels"], torch.tensor([0.92, 0.87])))
        finally:
            Path(tmp_path).unlink()

    def test_collate_variable_lengths(self):
        batch = [
            {
                "task": self.task,
                "ius": self.ius[:3],
                "labels": torch.tensor(self.labels[:3]),
            },
            {
                "task": self.task,
                "ius": self.ius[:1],
                "labels": torch.tensor(self.labels[:1]),
            },
        ]
        result = collate_fn(batch)
        self.assertEqual(len(result["tasks"]), 2)
        self.assertEqual(len(result["ius_batch"]), 2)
        self.assertEqual(result["labels"].shape, (2, 3))  # max_N=3
        self.assertEqual(result["labels"][1, 1].item(), 0.0)  # padded with 0.0


if __name__ == "__main__":
    unittest.main()
