import unittest

import numpy as np

from msi_platform.environment import CLOUD, InformationEnv
from msi_platform.gym_wrapper import GYMNASIUM_AVAILABLE, InformationGymEnv, ObservationEncoder
from msi_platform.models import InformationUnit, TaskSpec


def units():
    return [
        InformationUnit("u1", "patient_identity", "alice", 0.05, 0.95),
        InformationUnit("u2", "disease", "hiv", 0.45, 0.35),
        InformationUnit("u3", "lab_indicator", "cd4=123", 0.35, 0.25),
    ]


class ObservationEncoderTests(unittest.TestCase):
    def test_encoder_returns_multi_input_policy_observation(self):
        env = InformationEnv(units(), TaskSpec("treatment", "treatment advice"))
        state = env.reset()

        obs = ObservationEncoder(max_units=4).encode(state)

        self.assertEqual(set(obs), {"task", "current_unit", "selected", "remaining", "action_history"})
        self.assertEqual(obs["task"].shape, (3,))
        self.assertEqual(obs["current_unit"].shape, (9,))
        self.assertEqual(obs["selected"].shape, (4, 9))
        self.assertEqual(obs["remaining"].shape, (4, 9))
        self.assertEqual(obs["action_history"].shape, (4,))
        self.assertEqual(obs["task"].dtype, np.float32)

    def test_encoder_updates_selected_after_step(self):
        env = InformationEnv(units(), TaskSpec("treatment", "treatment advice"))
        env.reset()
        state, _, _, _ = env.step(CLOUD)

        obs = ObservationEncoder(max_units=4).encode(state)

        self.assertGreater(obs["selected"][0].sum(), 0.0)
        self.assertEqual(obs["action_history"][0], float(CLOUD + 1))


class InformationGymEnvTests(unittest.TestCase):
    def test_wrapper_requires_gymnasium_when_dependency_is_absent(self):
        if GYMNASIUM_AVAILABLE:
            self.skipTest("gymnasium is installed in this environment")

        with self.assertRaisesRegex(RuntimeError, "gymnasium"):
            InformationGymEnv(units(), TaskSpec("treatment", "treatment advice"))


if __name__ == "__main__":
    unittest.main()

