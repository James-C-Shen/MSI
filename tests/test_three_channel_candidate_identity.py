from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.recovery_attack import run_recovery_attack
from te_msi.audit.schemas import CandidateScore


class Scorer:
    model_path = "fake-model"
    model_revision = "fake-revision"
    dtype_name = "fp32"
    tokenizer = None
    temperature = 1.0

    def diagnostics(self):
        return {"model_load_count": 1}

    def score_candidates(self, prompt, candidates, target):
        probability = 1.0 / len(candidates)
        return [CandidateScore(value, value.lower(), -1.0, -1.0, 1, probability, index + 1, value == target, probability, None) for index, value in enumerate(candidates)]


def _row():
    return {
        "minimal_cloud_request": "A patient has an older adult profile.",
        "cloud_observation": {"task": {"domain": "medical", "task_type": "diagnosis"}},
        "request_emission_manifest": [{"unit_id": "I1", "emission_status": "emitted", "emitted_text": "older adult", "request_span": [19, 31]}],
    }


def test_three_channels_share_candidate_set_hash_and_target(tmp_path: Path):
    result = run_recovery_attack(
        _row(),
        {"unit_id": "I1", "raw_content": "65", "semantic_category": "age", "action": "obfuscate", "transformed_content": "older adult"},
        ["65", "42", "70"], Scorer(), AttackCache(tmp_path / "cache.jsonl"),
    )
    metadata = result.metadata
    assert metadata["candidate_set_hash_consistent"]
    assert len(set(metadata["candidate_set_hashes"].values())) == 1
    assert result.actual_candidate_count == 3
    assert all(any(score.is_target for score in scores) for scores in result.candidate_scores_by_channel.values())
