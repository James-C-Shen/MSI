import unittest

from msi_platform.environment import CLOUD, LOCAL
from msi_platform.models import InformationUnit, TaskSpec, TrainingExample
from msi_platform.mdp_training import TabularMDPTrainer


def example() -> TrainingExample:
    return TrainingExample(
        example_id="mdp-1",
        task=TaskSpec("treatment", "治疗建议", utility_threshold=0.75),
        prompt="synthetic",
        units=[
            InformationUnit("u1", "patient_identity", "张三", 0.05, 0.95),
            InformationUnit("u2", "disease", "HIV", 0.45, 0.35),
            InformationUnit("u3", "lab_indicator", "CD4=123", 0.35, 0.25),
            InformationUnit("u4", "task_goal", "生成治疗建议", 0.25, 0.05),
        ],
    )


class TabularMDPTrainerTests(unittest.TestCase):
    def test_trainer_learns_nontrivial_four_action_policy(self):
        trainer = TabularMDPTrainer(learning_rate=0.2, epsilon=0.3, seed=5)

        before = trainer.evaluate([example()])["average_reward"]
        history = trainer.train([example()], episodes=300)
        after = trainer.evaluate([example()])["average_reward"]
        actions = trainer.policy_actions(example())

        self.assertEqual(len(history), 300)
        self.assertGreater(after, before)
        self.assertEqual(actions["u1"], LOCAL)
        self.assertIn(CLOUD, actions.values())


if __name__ == "__main__":
    unittest.main()

