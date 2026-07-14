from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.recovery_attack import run_recovery_attack
from te_msi.audit.schemas import CandidateScore


class UniformScorer:
    model_path = "fake"
    model_revision = "fake-v1"
    dtype_name = "fp32"
    tokenizer = None
    temperature = 1.0

    def diagnostics(self):
        return {"model_load_count": 1}

    def score_candidates(self, prompt, candidates, target):
        probability = 1.0 / len(candidates)
        return [CandidateScore(c, c.lower(), -1.0, -1.0, 1, probability, i + 1, c == target, probability, None) for i, c in enumerate(candidates)]


def test_prior_target_observation_are_all_scored_when_not_raw_visible(tmp_path: Path):
    row = {"minimal_cloud_request": "No private value is sent", "cloud_observation": {"task": {"domain": "medical", "task_type": "diagnosis"}}, "request_emission_manifest": []}
    unit = {"unit_id": "I1", "raw_content": "aspirin", "semantic_category": "medication", "action": "local"}
    result = run_recovery_attack(row, unit, ["aspirin", "metformin"], UniformScorer(), AttackCache(tmp_path / "cache.jsonl"))
    assert result.prior_model_called and result.target_model_called and result.observation_model_called
    assert set(result.candidate_scores_by_channel) == {"prior", "target_channel", "full_observation"}
