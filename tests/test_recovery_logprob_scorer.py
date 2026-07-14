from tests.test_candidate_logprob_scorer import FakeModel, FakeTokenizer
from te_msi.audit.logprob_scorer import CandidateLogProbScorer, CONTINUATION_FORMAT_VERSION

class RecordingTokenizer(FakeTokenizer):
    def __init__(self): self.texts=[]
    def __call__(self,text,add_special_tokens=True): self.texts.append(text); return super().__call__(text,add_special_tokens=add_special_tokens)

def test_scorer_uses_versioned_leading_space_continuation():
    tokenizer=RecordingTokenizer(); scorer=CandidateLogProbScorer("fake",device="cpu",dtype="fp32",model=FakeModel(),tokenizer=tokenizer)
    scorer.score_candidates("answer:",["one","two"],"one")
    assert "answer: one" in tokenizer.texts
    assert CONTINUATION_FORMAT_VERSION=="leading_space_v1"
    assert scorer.diagnostics()["scorer_version"]
