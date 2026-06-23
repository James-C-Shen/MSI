import json
import subprocess
import sys
import unittest

from te_msi import Action, Task, build_default_runner
from te_msi.exposure.tie import RuleBasedTIEEstimator
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_semantic_parser import RuleBasedTaskSemanticParser
from te_msi.policy.policy_runner import build_rule_based_policy
from te_msi.policy.progressive_disclosure import ProgressiveDisclosure
from te_msi.policy.backward_verifier import BackwardMinimalityVerifier
from te_msi.transforms.cloud_observation import CloudObservationBuilder
from te_msi.utility.utility_estimator import RuleBasedUtilityEstimator


PROMPT = "Zhang San visited Beijing Union Hospital yesterday, diagnosed with HIV, CD4=123, generate treatment advice."


class TEMSIMilestone1Tests(unittest.TestCase):
    def test_rule_parser_and_semantic_parser_enrich_units(self):
        task = Task("demo", "medical_recommendation", "generate treatment advice", utility_threshold=0.8)
        units = RuleInformationParser().parse(PROMPT, task)
        units = RuleBasedTaskSemanticParser().enrich(units, task)
        by_category = {unit.category: unit for unit in units}

        self.assertIn("name", by_category)
        self.assertIn("hospital", by_category)
        self.assertIn("disease", by_category)
        self.assertIn("lab_test", by_category)
        self.assertIn("task_goal", by_category)
        self.assertEqual(by_category["name"].role, "identifier")
        self.assertGreater(by_category["disease"].task_dependency, by_category["hospital"].task_dependency)
        self.assertGreater(by_category["name"].sensitivity, by_category["task_goal"].sensitivity)
        self.assertTrue(all(unit.uid.startswith("u") for unit in units))

    def test_cloud_observation_and_tie_exposure_breakdown_are_rule_based(self):
        task = Task("demo", "medical_recommendation", "generate treatment advice", utility_threshold=0.8)
        units = RuleBasedTaskSemanticParser().enrich(RuleInformationParser().parse(PROMPT, task), task)
        policy = build_rule_based_policy(units, task)
        observation = CloudObservationBuilder().build(units, task, policy)
        exposure = RuleBasedTIEEstimator().compute(units, task, policy)

        self.assertNotIn("Zhang San", observation.text)
        self.assertIn("immune_system_disease", observation.text)
        self.assertTrue(any(unit.ell_total > 0 for unit in observation.processed_units))
        self.assertGreater(exposure.tie, 0.0)
        self.assertGreaterEqual(exposure.raw_score, exposure.direct_exposure)
        self.assertIn("unit_exposures", exposure.details)

    def test_progressive_disclosure_reaches_threshold_and_backward_verifier_keeps_minimal_policy(self):
        task = Task("demo", "medical_recommendation", "generate treatment advice", utility_threshold=0.8)
        units = RuleBasedTaskSemanticParser().enrich(RuleInformationParser().parse(PROMPT, task), task)
        utility = RuleBasedUtilityEstimator()
        tie = RuleBasedTIEEstimator()
        progressive = ProgressiveDisclosure(utility, tie)
        verifier = BackwardMinimalityVerifier(utility, tie)

        policy = progressive.run(units, task)
        verified = verifier.verify(units, task, policy)
        observation = CloudObservationBuilder().build(units, task, verified)

        self.assertGreaterEqual(utility.predict(task, observation), task.utility_threshold)
        self.assertEqual(verified.actions[[u for u in units if u.category == "name"][0].uid], Action.LOCAL)
        self.assertIn(Action.OBFUSCATE, set(verified.actions.values()))

    def test_end_to_end_runner_returns_required_milestone1_fields(self):
        task = Task("demo", "medical_recommendation", "generate treatment advice", utility_threshold=0.8)
        result = build_default_runner().run(PROMPT, task)
        payload = result.to_dict()

        self.assertEqual(payload["task"]["task_type"], "medical_recommendation")
        self.assertGreaterEqual(payload["utility_pred"], 0.8)
        self.assertIn("policy", payload)
        self.assertIn("cloud_observation", payload)
        self.assertIn("exposure", payload)
        self.assertIn("final_output", payload)
        self.assertNotIn("Zhang San", payload["cloud_observation"]["text"])

    def test_run_inference_script_outputs_json(self):
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/run_inference.py",
                "--prompt",
                PROMPT,
                "--task-type",
                "medical_recommendation",
                "--threshold",
                "0.8",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)

        self.assertGreaterEqual(payload["utility_pred"], 0.8)
        self.assertIn("TIE", payload["exposure"])


if __name__ == "__main__":
    unittest.main()
