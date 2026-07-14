from __future__ import annotations

from te_msi.audit.compact_teacher_store import CandidateDictionary, stable_row_id


def target(*, deterministic: bool = False, row_suffix: str = "1", actual_count: int = 4):
    candidates = ["alpha", "beta", "gamma", "delta"][:actual_count]

    def scores(offset: float):
        return [{
            "candidate": value,
            "mean_logprob": -float(index + 1) + offset,
            "total_logprob": -float((index + 1) * 2) + offset,
            "token_count": index + 1,
            "is_target": index == 1,
        } for index, value in enumerate(candidates)]

    channel_scores = {
        "prior": scores(0.0),
        "target_channel": scores(0.1),
        "full_observation": [] if deterministic else scores(0.2),
    }
    return {
        "metadata": {
            "row_id": stable_row_id(f"sample-{row_suffix}", "privacy_first", "I1"),
            "dataset": "medqa", "partition": "student_train",
            "sample_id": f"sample-{row_suffix}", "policy_name": "privacy_first",
            "unit_id": "I1", "mention_id": "I1", "entity_group_id_hash": "entity-hash",
            "canonical_category": "person_name", "action": "obfuscate",
            "strategy": "mask_partial", "emission_status": "emitted",
            "attacker_profile": "profile", "locator_mode": "request_only",
            "configured_candidate_count": 16, "actual_candidate_count": actual_count,
            "correct_candidate_index": 1, "target_injected_for_evaluation": False,
            "deterministic_observation": deterministic,
            "current_target_exact_emitted": False,
            "raw_visible_in_actual_request": deterministic,
            "same_entity_visible_elsewhere": False,
            "candidate_set_hash": "candidate-hash", "candidate_hash_match_pass": True,
            "prompt_hash_prior": "p1", "prompt_hash_target": "p2",
            "prompt_hash_observation": None if deterministic else "p3",
            "request_hash": "request-hash", "prompt_guard_pass": True,
            "candidate_pool_source": "teacher_calibration+student_train",
            "candidate_pool_version": "pool-v1", "warnings": [], "error_code": None,
        },
        "channel_scores": channel_scores,
    }


def write_fixture(tmp_path, *, deterministic: bool = False, run_hash: str = "run-hash"):
    from te_msi.audit.compact_teacher_store import write_teacher_shard
    dictionary = CandidateDictionary()
    done = write_teacher_shard(
        tmp_path, shard_id=0, partition="student_train", dataset="medqa",
        targets=[target(deterministic=deterministic)], candidate_dictionary=dictionary,
        run_config_hash=run_hash, git_commit="abc", max_candidates=16,
    )
    return done, dictionary
