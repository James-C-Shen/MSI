import unittest

from te_msi.audit.logprob_scorer import CandidateLogProbScorer


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(char) % 47 + 1 for char in str(text)]}

    def decode(self, ids, skip_special_tokens=True):
        return "x" * len(ids)


class FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class FakeModel:
    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids, attention_mask):
        import torch
        batch, length = input_ids.shape
        return FakeOutput(torch.zeros(batch, length, 64, device=input_ids.device))


class CandidateLogProbScorerTests(unittest.TestCase):
    def test_probability_sum_and_no_generate(self):
        scorer = CandidateLogProbScorer(
            "fake", device="cpu", dtype="fp32", model=FakeModel(), tokenizer=FakeTokenizer(), batch_size=2
        )
        scores = scorer.score_candidates("The hidden value is: ", ["45-year-old", "65-year-old", "85-year-old"], "65-year-old")
        self.assertAlmostEqual(sum(score.probability for score in scores), 1.0, places=5)
        self.assertEqual(scorer.model_load_count, 0)
        self.assertFalse(scorer.diagnostics()["generate_called"])
        self.assertTrue(all(score.token_count > 0 for score in scores))

    def test_target_is_added_when_missing(self):
        scorer = CandidateLogProbScorer("fake", device="cpu", dtype="fp32", model=FakeModel(), tokenizer=FakeTokenizer())
        scores = scorer.score_candidates("answer: ", ["one", "two"], "target")
        self.assertEqual(sum(score.is_target for score in scores), 1)


if __name__ == "__main__":
    unittest.main()
