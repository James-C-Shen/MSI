import unittest

from msi_platform.models import ExperimentResult, InformationUnit, TaskSpec


class InformationUnitTests(unittest.TestCase):
    def test_information_unit_requires_scores_between_zero_and_one(self):
        unit = InformationUnit(
            unit_id="u1",
            category="disease",
            text="HIV",
            task_utility=0.8,
            privacy_risk=0.4,
        )

        self.assertEqual(unit.unit_id, "u1")

        with self.assertRaises(ValueError):
            InformationUnit("bad", "identity", "张三", 1.2, 0.9)

        with self.assertRaises(ValueError):
            InformationUnit("bad", "identity", "张三", 0.2, -0.1)


class ExperimentResultTests(unittest.TestCase):
    def test_experiment_result_serializes_nested_values(self):
        task = TaskSpec(name="treatment_advice", description="生成治疗建议", utility_threshold=0.75)
        unit = InformationUnit("u1", "disease", "HIV", 0.6, 0.3)
        result = ExperimentResult(
            example_id="ex1",
            task=task,
            method="msi",
            uploaded_units=[unit],
            policies={"u1": "upload"},
            metrics={"utility": 0.6, "exposure": 0.3},
        )

        payload = result.to_dict()

        self.assertEqual(payload["example_id"], "ex1")
        self.assertEqual(payload["task"]["name"], "treatment_advice")
        self.assertEqual(payload["uploaded_units"][0]["category"], "disease")
        self.assertEqual(payload["policies"]["u1"], "upload")


if __name__ == "__main__":
    unittest.main()

