from __future__ import annotations

import math

from te_msi.exposure.recoverability_features import (
    FEATURE_SCHEMA_VERSION,
    OBSERVATION_FEATURES,
    PRIOR_FEATURES,
    TARGET_FEATURES,
    feature_schema_artifact,
)
from te_msi.exposure.recoverability_gbt import GBTRecoverabilityArtifactMetadata


def synthetic_rows(count: int = 120):
    rows = []
    for index in range(count):
        action = ("local", "abstract", "obfuscate", "retain")[index % 4]
        base = {
            "dataset": ("medqa", "casehold", "sharegpt", "wildchat")[index % 4],
            "domain": "medical" if index % 4 < 2 else "open_domain",
            "semantic_category": ("age", "location", "condition")[index % 3],
            "attacker_profile_id": "test_profile",
            "candidate_support_bucket": "ge_16",
            "configured_candidate_count": 16,
            "effective_candidate_count": 16,
            "available_decoy_count": 30,
            "raw_char_length": 2 + index % 23,
            "raw_token_length": 1 + index % 5,
            "raw_contains_digit": index % 2 == 0,
            "raw_contains_letters": index % 2 == 1,
            "raw_contains_punctuation": False,
            "raw_numeric_type": index % 3 == 0,
            "raw_identifier_like": index % 5 == 0,
            "action": action,
            "transform_strategy": f"strategy_{index % 5}",
            "emission_status": "emitted" if action != "local" else "local_hidden",
            "visible_to_cloud": action != "local",
            "transformed_value_exists": action != "local",
            "current_mention_exact_emitted": False,
            "current_mention_emitted_span_length": index % 12,
            "transformed_char_length": index % 18,
            "transformed_token_length": index % 4,
            "raw_transformed_length_ratio": (index % 10) / 10,
            "char_overlap_ratio": (index % 7) / 7,
            "token_overlap_ratio": (index % 5) / 5,
            "normalized_edit_similarity": (index % 9) / 9,
            "raw_substring_in_transformed": False,
            "transformed_substring_in_raw": False,
            "prefix_preservation_ratio": (index % 4) / 4,
            "suffix_preservation_ratio": (index % 3) / 3,
            "digit_preservation_ratio": (index % 6) / 6,
            "alphabetic_preservation_ratio": (index % 8) / 8,
            "mask_character_count": index % 4,
            "placeholder_flag": index % 7 == 0,
            "bucket_strategy_flag": index % 5 == 0,
            "generalization_flag": index % 5 == 1,
            "canonicalization_flag": index % 5 == 2,
            "exact_preserving_metadata": False,
            "request_boundary_match_type": f"match_{index % 3}",
            "direct_visibility_score": (index % 11) / 10,
            "raw_in_actual_request": False,
            "partial_raw_coverage": (index % 10) / 10,
            "same_entity_visible_elsewhere": False,
            "entity_mention_count": 1 + index % 3,
            "visible_entity_mention_count": index % 3,
            "local_entity_mention_count": index % 2,
            "visible_parent_flag": False,
            "visible_child_count": index % 2,
            "overlap_suppression_status": False,
            "emitted_via_parent_flag": False,
            "actual_request_char_length": 30 + index,
            "actual_request_token_length": 5 + index % 20,
            "visible_iu_count": 1 + index % 6,
            "retained_iu_count": index % 4,
            "abstracted_iu_count": index % 3,
            "obfuscated_iu_count": index % 2,
            "local_iu_count": index % 5,
            "same_category_visible_iu_count": index % 3,
            "total_entity_count": 1 + index % 5,
            "repeated_entity_count": index % 2,
            "raw_request_lexical_overlap_ratio": (index % 10) / 10,
            "transformed_request_overlap_ratio": (index % 7) / 7,
            "prefix_request_coverage": (index % 4) / 4,
            "suffix_request_coverage": (index % 5) / 5,
            "numeric_request_coverage": (index % 6) / 6,
            "request_category_clue_count": index % 4,
            "generic_collision_flag": False,
            "boundary_warning_count": index % 2,
            "final_observation_available": True,
        }
        signal = 0.08 + 0.7 * base["direct_visibility_score"] + 0.14 * (action == "retain")
        observation = min(0.98, max(0.02, signal))
        target = min(0.95, max(0.03, 0.1 + 0.6 * base["char_overlap_ratio"] + 0.1 * (action == "retain")))
        prior = min(0.8, max(0.02, 0.05 + 0.02 * base["raw_char_length"]))
        rows.append({
            "prior_features": {name: base.get(name) for name in PRIOR_FEATURES},
            "target_features": {name: base.get(name) for name in TARGET_FEATURES},
            "observation_features": {name: base.get(name) for name in OBSERVATION_FEATURES},
            "label_p_prior": prior,
            "label_p_target": target,
            "label_p_obs": observation,
            "sample_weight": 1.0,
            "deterministic_target": False,
            "deterministic_observation": False,
        })
    return rows


def metadata():
    schema = feature_schema_artifact()
    return GBTRecoverabilityArtifactMetadata(
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        feature_schema_hash=schema["schema_hash"],
        attacker_profile_id="test_profile",
        candidate_count_policy=16,
        teacher_model_profile="fake_teacher",
        prompt_version="fake_prompt",
        scorer_version="fake_scorer",
    )


def prediction_row(row):
    return {
        "prior_features": row["prior_features"],
        "target_features": row["target_features"],
        "observation_features": row["observation_features"],
        "deterministic_evidence": {"final_observation_available": True},
    }
