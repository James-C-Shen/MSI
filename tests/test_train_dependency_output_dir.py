import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import scripts.train_dependency as train_dependency


class TrainDependencyOutputDirTest(unittest.TestCase):
    def test_output_dir_and_checkpoint_name_are_used(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "checkpoints" / "test_domain"
            train_path = Path(tmpdir) / "train.jsonl"
            train_path.write_text("{}", encoding="utf-8")

            class FakeDataset:
                def __len__(self):
                    return 1

            class FakeTrainer:
                def __init__(self, model, config, device, model_cfg):
                    self.config = config

                def fit(self, train_dataset, val_dataset=None):
                    path = Path(self.config.checkpoint_dir) / self.config.checkpoint_name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"checkpoint")
                    return {"val_loss": [0.1], "val_mae": [0.2]}

            with mock.patch.object(
                train_dependency.DependencyDataset,
                "from_jsonl",
                return_value=FakeDataset(),
            ), mock.patch.object(train_dependency, "DependencyModel", return_value=object()), mock.patch.object(
                train_dependency, "Trainer", FakeTrainer
            ), mock.patch(
                "sys.argv",
                [
                    "train_dependency.py",
                    "--train",
                    str(train_path),
                    "--model-config",
                    "configs/model.yaml",
                    "--config",
                    "configs/train.yaml",
                    "--domain",
                    "medical",
                    "--output-dir",
                    str(output_dir),
                    "--checkpoint-name",
                    "best_model.pt",
                    "--device",
                    "cpu",
                ],
            ):
                train_dependency.main()

            self.assertTrue((output_dir / "best_model.pt").exists())
            history = json.loads((output_dir / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(history["domain"], "medical")


if __name__ == "__main__":
    unittest.main()
