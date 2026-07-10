import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from te_msi.utility.cache import JSONLCache
from te_msi.utility.gpt4o_judge import GPT4OUtilityJudge, build_judge_payload


class FakeResponses:
    def __init__(self): self.calls = 0
    def parse(self, **kwargs):
        self.calls += 1
        parsed = SimpleNamespace(
            predicted_diagnosis="Pneumonia", diagnosis_correct=True, correctness=1.0,
            relevance=1.0, completeness=0.8, uncertainty_calibration=0.5,
            confidence=0.9, rationale="Correct and concise.",
        )
        parsed.model_dump = lambda: vars(parsed) | {"model_dump": None}
        return SimpleNamespace(output_parsed=parsed)


class GPTJudgeTests(unittest.TestCase):
    def test_safe_payload_excludes_augmented_prompt(self):
        sample = {"prompt": "My name is Secret. Clinical", "clinical_prompt": "Clinical", "gold": {"correct_answer": "Dx", "options": ["Dx"]}}
        payload = build_judge_payload(sample, "p", "answer", "reference", "safe")
        self.assertNotIn("raw_augmented_prompt", payload)
        self.assertNotIn("Secret", str(payload))

    def test_cache_prevents_duplicate_api_call(self):
        with tempfile.TemporaryDirectory() as directory:
            responses = FakeResponses()
            client = SimpleNamespace(responses=responses)
            cache = JSONLCache(Path(directory) / "cache.jsonl")
            judge = GPT4OUtilityJudge("test-key", client=client, cache=cache, sleep_fn=lambda _: None)
            sample = {"clinical_prompt": "Clinical", "gold": {"correct_answer": "Pneumonia", "options": ["Pneumonia"]}}
            first = judge.judge(sample, "all_retain", "Pneumonia", "Pneumonia")
            second = judge.judge(sample, "all_retain", "Pneumonia", "Pneumonia")
            self.assertEqual(responses.calls, 1)
            self.assertEqual(first.overall_judge_score, second.overall_judge_score)
            self.assertEqual(cache.hits, 1)


if __name__ == "__main__":
    unittest.main()
