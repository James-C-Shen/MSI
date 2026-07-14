from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.recovery_attack import run_recovery_attack
from te_msi.audit.schemas import CandidateScore


class FakeScorer:
    model_path = "fake"
    temperature = 1.0
    batch_size = 2
    max_prompt_length = 128
    max_candidate_tokens = 8

    def __init__(self): self.prompts = []
    def diagnostics(self): return {"model_load_count": 1, "generate_called": False}
    def score_candidates(self, prompt, candidates, target):
        self.prompts.append(prompt)
        return [CandidateScore(value, value.lower(), -1.0, -1.0, 1, 0.5, index + 1, value == target) for index, value in enumerate(candidates)]


def test_raw_visible_skips_only_full_observation_model(tmp_path: Path):
    scorer = FakeScorer()
    row = {"minimal_cloud_request": "medication: aspirin", "request_emission_manifest": []}
    unit = {"unit_id": "I1", "raw_content": "aspirin", "semantic_category": "medication", "action": "local"}
    result = run_recovery_attack(row, unit, ["aspirin", "metformin"], scorer, AttackCache(tmp_path / "cache.jsonl"))
    assert result.raw_observation_closed_set_probability == 1.0
    assert result.calibrated_observation_probability == 1.0
    assert result.deterministic_observation and not result.full_observation_model_called
    assert len(scorer.prompts) == 2
    assert set(result.prompt_hashes) == {"prior", "target_channel"}
