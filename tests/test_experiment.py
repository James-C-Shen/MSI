import json
import tempfile
import unittest
from pathlib import Path

from msi_platform.experiment import ExperimentRunner, load_examples


class ExperimentRunnerTests(unittest.TestCase):
    def test_load_examples_reads_jsonl_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "examples.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "ex1",
                        "task": "treatment_advice",
                        "description": "生成治疗建议",
                        "utility_threshold": 0.75,
                        "prompt": "张三昨天在北京协和医院确诊HIV，请根据CD4=123生成治疗建议。",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            examples = load_examples(path)

        self.assertEqual(examples[0]["id"], "ex1")
        self.assertEqual(examples[0]["task"], "treatment_advice")

    def test_runner_returns_results_for_baselines_and_msi(self):
        examples = [
            {
                "id": "ex1",
                "task": "treatment_advice",
                "description": "生成治疗建议",
                "utility_threshold": 0.75,
                "prompt": "张三昨天在北京协和医院确诊HIV，请根据CD4=123生成治疗建议。",
            }
        ]
        results = ExperimentRunner().run(examples)
        methods = {result.method for result in results}
        msi = next(result for result in results if result.method == "msi")
        full = next(result for result in results if result.method == "full_upload")

        self.assertEqual(methods, {"full_upload", "sensitive_redaction", "msi"})
        self.assertLess(msi.metrics["exposure"], full.metrics["exposure"])
        self.assertGreaterEqual(msi.metrics["utility"], 0.75)
        self.assertEqual(msi.policies["u1"], "local_only")


if __name__ == "__main__":
    unittest.main()

