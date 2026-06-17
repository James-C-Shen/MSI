import unittest

from msi_platform.environment import ABSTRACT, CLOUD, LOCAL, OBFUSCATE, InformationEnv, RewardWeights
from msi_platform.models import InformationUnit, TaskSpec


class FakeCloudModel:
    def generate(self, selected_prompt: str, task: TaskSpec) -> str:
        return selected_prompt


def exact_utility(response: str, ground_truth: str) -> float:
    required = {"hiv", "cd4=123", "treatment_advice"}
    return 1.0 if required.issubset(set(response.split(" | "))) else 0.2


def sample_units():
    return [
        InformationUnit("u1", "patient_identity", "alice", 0.05, 0.95),
        InformationUnit("u2", "medical_institution", "beijing_union_hospital", 0.10, 0.70),
        InformationUnit("u3", "disease", "hiv", 0.45, 0.35),
        InformationUnit("u4", "lab_indicator", "cd4=123", 0.35, 0.25),
        InformationUnit("u5", "task_goal", "treatment_advice", 0.25, 0.05),
    ]


class InformationEnvTests(unittest.TestCase):
    def test_reset_returns_task_selected_and_remaining_state(self):
        env = InformationEnv(sample_units(), TaskSpec("treatment", "treatment advice"), FakeCloudModel())

        state = env.reset()

        self.assertEqual(state["task"].name, "treatment")
        self.assertEqual(state["selected"], [])
        self.assertEqual(len(state["remaining"]), 5)
        self.assertEqual(state["current_unit"].category, "patient_identity")

    def test_step_applies_four_actions_and_final_reward_components(self):
        env = InformationEnv(
            sample_units(),
            TaskSpec("treatment", "treatment advice", utility_threshold=0.75),
            FakeCloudModel(),
            utility_fn=exact_utility,
            ground_truth="expected",
            reward_weights=RewardWeights(alpha=1.0, beta=1.0, gamma=0.01),
        )
        env.reset()

        env.step(LOCAL)
        env.step(ABSTRACT)
        env.step(CLOUD)
        env.step(CLOUD)
        state, reward, done, info = env.step(CLOUD)

        self.assertTrue(done)
        self.assertEqual(state["remaining"], [])
        self.assertEqual(
            [item.text for item in env.selected],
            ["tertiary_hospital", "hiv", "cd4=123", "treatment_advice"],
        )
        self.assertAlmostEqual(info["utility"], 1.0)
        self.assertAlmostEqual(info["privacy"], 0.35 + 0.25 + 0.05 + 0.4 * 0.70)
        self.assertGreater(info["communication"], 0.0)
        self.assertAlmostEqual(reward, info["utility"] - info["privacy"] - 0.01 * info["communication"])

    def test_obfuscate_reduces_privacy_and_transforms_sensitive_text(self):
        env = InformationEnv(
            sample_units()[2:3],
            TaskSpec("treatment", "treatment advice"),
            FakeCloudModel(),
        )
        env.reset()

        _, _, done, info = env.step(OBFUSCATE)

        self.assertTrue(done)
        self.assertEqual(env.selected[0].text, "immune_system_disease")
        self.assertAlmostEqual(info["privacy"], 0.2 * 0.35)


if __name__ == "__main__":
    unittest.main()

