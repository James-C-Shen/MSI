import unittest
from unittest import mock

import scripts.train_domain_model as train_domain_model


class TrainDomainModelCommandsTest(unittest.TestCase):
    def test_medical_commands_use_medical_paths(self):
        calls = []

        def fake_run(command, check):
            calls.append(command)

        with mock.patch.object(train_domain_model.subprocess, "run", side_effect=fake_run):
            train_domain_model.run_pipeline(
                domain="medical",
                num_samples=25,
                seed=7,
                shapley_samples=8,
                device="cpu",
                backbone_path="/models/all-MiniLM",
            )
        joined = "\n".join(" ".join(command) for command in calls)
        self.assertIn("generate_medical_prompts.py", joined)
        self.assertIn("data/shapley_train_medical.jsonl", joined)
        self.assertIn("checkpoints/medical", joined)

    def test_travel_commands_use_travel_paths_when_skipping_generate(self):
        calls = []

        def fake_run(command, check):
            calls.append(command)

        with mock.patch.object(train_domain_model.subprocess, "run", side_effect=fake_run):
            train_domain_model.run_pipeline(
                domain="travel",
                num_samples=25,
                seed=7,
                shapley_samples=8,
                device="cpu",
                skip_generate=True,
            )
        joined = "\n".join(" ".join(command) for command in calls)
        self.assertNotIn("generate_travel_prompts.py", joined)
        self.assertIn("data/shapley_train_travel.jsonl", joined)
        self.assertIn("checkpoints/travel", joined)


if __name__ == "__main__":
    unittest.main()
