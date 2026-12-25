"""Explicit attacker-knowledge profiles used by Recoverability audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AttackerKnowledgeProfile:
    profile_id: str
    version: str
    description: str
    knows_domain: bool = True
    knows_task_type: bool = True
    knows_semantic_category: bool = True
    knows_action: bool = True
    knows_transform_strategy: bool = True
    knows_transform_algorithm: bool = True
    knows_emission_status: bool = True
    sees_actual_cloud_request: bool = True
    sees_request_metadata: bool = True
    sees_candidate_distribution: bool = True
    candidate_pool_source_split: str = "calibration"
    max_candidates: int = 16
    target_injection_for_evaluation: bool = True
    white_box: bool = True
    knows_answer_options: bool = False
    sees_masked_source_locator: bool = False
    locator_mode: str = "request_only"
    actual_candidate_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def knowledge_summary(self) -> dict[str, Any]:
        value = self.to_dict()
        return {key: value[key] for key in value if key.startswith(("knows_", "sees_")) or key in {
            "candidate_pool_source_split", "max_candidates", "target_injection_for_evaluation",
            "white_box", "locator_mode", "actual_candidate_count",
        }}


MEDQA_CLOSED_SET_WHITE_BOX_V1 = AttackerKnowledgeProfile(
    profile_id="medqa_closed_set_white_box_v1", version="attacker_knowledge_v1",
    description="Compatibility closed-set white-box profile.",
)
MEDQA_CALIBRATION_POOL_WHITE_BOX_V2 = AttackerKnowledgeProfile(
    profile_id="medqa_calibration_pool_white_box_v2", version="attacker_knowledge_v2",
    description="Calibration-only decoy pool; no held-out answer-option augmentation.",
)
MEDQA_OPTION_AWARE_WHITE_BOX_V2 = AttackerKnowledgeProfile(
    profile_id="medqa_option_aware_white_box_v2", version="attacker_knowledge_v2",
    description="Calibration decoys plus answer options visible to the cloud.",
    knows_answer_options=True,
)
MEDQA_MASKED_LOCATOR_WHITE_BOX_V2 = AttackerKnowledgeProfile(
    profile_id="medqa_masked_locator_white_box_v2", version="attacker_knowledge_v2",
    description="Calibration-only decoys with a masked-source target locator.",
    sees_masked_source_locator=True, locator_mode="masked_source",
)

# v3 names are intentionally separate from the v2 compatibility profiles.  A
# calibration artifact must never be silently reused across profile versions,
# even when their boolean knowledge flags happen to be equal.
MEDQA_CALIBRATION_POOL_WHITE_BOX_V3 = AttackerKnowledgeProfile(
    profile_id="medqa_calibration_pool_white_box_v3", version="attacker_knowledge_v3",
    description=(
        "White-box attacker with same-category decoys from the calibration split; "
        "no answer-option augmentation and no masked source locator."
    ),
    sees_actual_cloud_request=True,
    candidate_pool_source_split="calibration",
)
MEDQA_OPTION_AWARE_WHITE_BOX_V3 = AttackerKnowledgeProfile(
    profile_id="medqa_option_aware_white_box_v3", version="attacker_knowledge_v3",
    description=(
        "Calibration-pool white-box attacker that also knows the answer options "
        "actually present in the cloud request."
    ),
    knows_answer_options=True,
    sees_actual_cloud_request=True,
    candidate_pool_source_split="calibration",
)
MEDQA_MASKED_LOCATOR_WHITE_BOX_V3 = AttackerKnowledgeProfile(
    profile_id="medqa_masked_locator_white_box_v3", version="attacker_knowledge_v3",
    description=(
        "Calibration-pool white-box attacker with a masked source locator that "
        "contains no target raw value."
    ),
    sees_masked_source_locator=True,
    locator_mode="masked_source",
    sees_actual_cloud_request=True,
    candidate_pool_source_split="calibration",
)

ATTACKER_KNOWLEDGE_PROFILES = {
    profile.profile_id: profile for profile in (
        MEDQA_CLOSED_SET_WHITE_BOX_V1, MEDQA_CALIBRATION_POOL_WHITE_BOX_V2,
        MEDQA_OPTION_AWARE_WHITE_BOX_V2, MEDQA_MASKED_LOCATOR_WHITE_BOX_V2,
        MEDQA_CALIBRATION_POOL_WHITE_BOX_V3, MEDQA_OPTION_AWARE_WHITE_BOX_V3,
        MEDQA_MASKED_LOCATOR_WHITE_BOX_V3,
    )
}


def get_attacker_knowledge_profile(profile_id: str | None = None) -> AttackerKnowledgeProfile:
    resolved = profile_id or MEDQA_CLOSED_SET_WHITE_BOX_V1.profile_id
    try:
        return ATTACKER_KNOWLEDGE_PROFILES[resolved]
    except KeyError as exc:
        raise ValueError(f"Unknown attacker knowledge profile: {resolved}") from exc
