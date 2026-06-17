import unittest

from msi_platform.baselines import FullUploadBaseline, SensitiveRedactionBaseline
from msi_platform.evaluator import Evaluator
from msi_platform.models import InformationUnit, TaskSpec
from msi_platform.policy import PolicyEngine
from msi_platform.selector import GreedyMSISelector


def sample_units():
    return [
        InformationUnit("u1", "patient_identity", "张三", 0.05, 0.95),
        InformationUnit("u2", "medical_institution", "北京协和医院", 0.10, 0.70),
        InformationUnit("u3", "disease", "HIV", 0.45, 0.35),
        InformationUnit("u4", "lab_indicator", "CD4=123", 0.35, 0.25),
        InformationUnit("u5", "task_goal", "生成治疗建议", 0.25, 0.05),
    ]


class SelectorPolicyEvaluatorTests(unittest.TestCase):
    def test_greedy_selector_reaches_threshold_with_lower_risk_task_units(self):
        task = TaskSpec("treatment_advice", "生成治疗建议", utility_threshold=0.75)
        selected = GreedyMSISelector().select(task, sample_units())

        self.assertEqual([unit.category for unit in selected], ["task_goal", "lab_indicator", "disease"])
        self.assertGreaterEqual(sum(unit.task_utility for unit in selected), 0.75)
        self.assertNotIn("patient_identity", {unit.category for unit in selected})

    def test_policy_engine_maps_selected_and_sensitive_units_to_actions(self):
        units = sample_units()
        selected = [units[2], units[3], units[4]]
        policies = PolicyEngine().assign(units, selected)

        self.assertEqual(policies["u3"], "upload")
        self.assertEqual(policies["u4"], "upload")
        self.assertEqual(policies["u5"], "upload")
        self.assertEqual(policies["u1"], "local_only")
        self.assertEqual(policies["u2"], "abstract")

    def test_evaluator_reports_exposure_utility_and_upload_ratio(self):
        units = sample_units()
        selected = [units[2], units[3], units[4]]
        metrics = Evaluator().metrics(all_units=units, uploaded_units=selected)

        self.assertAlmostEqual(metrics["utility"], 1.05)
        self.assertAlmostEqual(metrics["exposure"], 0.65)
        self.assertAlmostEqual(metrics["upload_ratio"], 0.6)

    def test_baselines_return_full_upload_and_sensitive_redaction_sets(self):
        units = sample_units()

        self.assertEqual(len(FullUploadBaseline().select(units)), 5)
        redacted = SensitiveRedactionBaseline().select(units)

        self.assertEqual([unit.category for unit in redacted], ["disease", "lab_indicator", "task_goal"])


if __name__ == "__main__":
    unittest.main()

