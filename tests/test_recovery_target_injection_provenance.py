from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile
from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.recovery_attack import run_recovery_attack
from tests.test_recovery_three_channel_execution import UniformScorer


def test_recovery_preserves_pre_injection_candidate_pool_provenance(tmp_path):
    pool = {
        "version": "pool", "categories": {"medication": ["aspirin", "metformin", "lisinopril"]},
        "metadata": {"seed": 42, "source_split": "teacher_calibration+student_train"},
    }
    candidates, metadata = CandidatePoolBuilder().candidates_for_with_metadata(
        pool, "medication", "warfarin", max_candidates=16,
    )
    assert "warfarin" in candidates
    assert metadata["target_injected_for_evaluation"] is True
    row = {"minimal_cloud_request": "Discuss an anticoagulant", "task": {"domain": "medical"}}
    unit = {
        "unit_id": "I1", "semantic_category": "medication", "action": "abstract",
        "raw_content": "warfarin", "transformed_content": "an anticoagulant",
        "metadata": {"transform": {"strategy": "medication_abstraction"}},
    }
    result = run_recovery_attack(
        row, unit, candidates, UniformScorer(), AttackCache(tmp_path / "cache.jsonl"),
        attacker_profile=get_attacker_knowledge_profile(), candidate_pool_metadata=metadata,
    )
    assert result.target_injected_for_evaluation is True
    assert result.target_was_in_pool_before_injection is False
    assert result.metadata["target_injected_for_evaluation"] is True
