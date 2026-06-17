import unittest

from msi_platform.models import InformationUnit, TaskSpec, TrainingExample
from msi_platform.rl import LinearPolicy, PolicyGradientTrainer, RewardConfig


def training_example() -> TrainingExample:
    return TrainingExample(
        example_id="toy-rl",
        task=TaskSpec("treatment_advice", "生成治疗建议", utility_threshold=0.75),
        prompt="synthetic",
        units=[
            InformationUnit("u1", "patient_identity", "张三", 0.05, 0.95),
            InformationUnit("u2", "medical_institution", "北京协和医院", 0.10, 0.70),
            InformationUnit("u3", "disease", "HIV", 0.45, 0.35),
            InformationUnit("u4", "lab_indicator", "CD4=123", 0.35, 0.25),
            InformationUnit("u5", "task_goal", "生成治疗建议", 0.25, 0.05),
        ],
    )


class PolicyGradientTrainerTests(unittest.TestCase):
    def test_trainer_learns_selection_that_reaches_threshold_with_lower_exposure(self):
        example = training_example()
        policy = LinearPolicy(seed=7)
        trainer = PolicyGradientTrainer(
            policy=policy,
            reward_config=RewardConfig(exposure_weight=0.8, threshold_penalty=2.0),
            learning_rate=0.08,
            seed=7,
        )

        before = trainer.evaluate([example])["average_reward"]
        history = trainer.train([example], epochs=250)
        after = trainer.evaluate([example])["average_reward"]
        selected = policy.select(example.units)
        categories = {unit.category for unit in selected}
        utility = sum(unit.task_utility for unit in selected)
        exposure = sum(unit.exposure_cost for unit in selected)

        self.assertEqual(len(history), 250)
        self.assertGreater(after, before)
        self.assertGreaterEqual(utility, example.task.utility_threshold)
        self.assertLess(exposure, sum(unit.exposure_cost for unit in example.units))
        self.assertNotIn("patient_identity", categories)


if __name__ == "__main__":
    unittest.main()

