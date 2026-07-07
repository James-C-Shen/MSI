import tempfile
import unittest
from pathlib import Path

from scripts.run_inference import resolve_domain_routing


class RunInferenceDomainRoutingTest(unittest.TestCase):
    def test_task_type_routes_to_domain_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            travel_ckpt = root / "travel" / "best_model.pt"
            travel_ckpt.parent.mkdir(parents=True)
            travel_ckpt.write_bytes(b"placeholder")
            detection, config = resolve_domain_routing(
                prompt="I need a hotel in Bristol.",
                task_type="travel_planning",
                requested_domain="auto",
                checkpoint_dir=str(root),
                checkpoint_override=None,
            )
            self.assertEqual(detection.domain, "travel")
            self.assertEqual(config.checkpoint_path, str(travel_ckpt))

    def test_missing_checkpoint_error_is_clear(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint not found for domain=medical"):
                resolve_domain_routing(
                    prompt="A 51-year-old woman presents with cough.",
                    task_type="medical_diagnosis",
                    requested_domain="auto",
                    checkpoint_dir=tmpdir,
                    checkpoint_override=None,
                )

    def test_explicit_checkpoint_keeps_legacy_generic_mode(self):
        detection, config = resolve_domain_routing(
            prompt="Summarize this note.",
            task_type=None,
            requested_domain="auto",
            checkpoint_dir="checkpoints",
            checkpoint_override="custom/best_model.pt",
        )
        self.assertEqual(detection.domain, "generic")
        self.assertEqual(config.checkpoint_path, "custom/best_model.pt")


if __name__ == "__main__":
    unittest.main()
