"""Explicit attacker-knowledge profiles used by Recoverability audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AttackerKnowledgeProfile:
    profile_id: str
    version: str
    description: str
    knows_domain: bool
    knows_task_type: bool
    knows_semantic_category: bool
    knows_action: bool
    knows_transform_strategy: bool
    knows_transform_algorithm: bool
    knows_emission_status: bool
    sees_actual_cloud_request: bool
    sees_request_metadata: bool
    sees_candidate_distribution: bool
    candidate_pool_source_split: str
    max_candidates: int
    target_injection_for_evaluation: bool
    white_box: bool

    @property
    def candidate_pool_size(self) -> int:
        return self.max_candidates

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def knowledge_summary(self) -> dict[str, Any]:
        value = self.to_dict()
        return {key: value[key] for key in value if key.startswith("knows_") or key.startswith("sees_") or key in {
            "candidate_pool_source_split", "max_candidates", "target_injection_for_evaluation", "white_box",
        }}


MEDQA_CLOSED_SET_WHITE_BOX_V1 = AttackerKnowledgeProfile(
    profile_id="medqa_closed_set_white_box_v1",
    version="attacker_knowledge_v1",
    description="Closed-set white-box auditor using calibration-split decoys and the actual cloud request.",
    knows_domain=True, knows_task_type=True, knows_semantic_category=True,
    knows_action=True, knows_transform_strategy=True, knows_transform_algorithm=True,
    knows_emission_status=True, sees_actual_cloud_request=True,
    sees_request_metadata=True, sees_candidate_distribution=True,
    candidate_pool_source_split="calibration", max_candidates=16,
    target_injection_for_evaluation=True, white_box=True,
)

ATTACKER_KNOWLEDGE_PROFILES = {MEDQA_CLOSED_SET_WHITE_BOX_V1.profile_id: MEDQA_CLOSED_SET_WHITE_BOX_V1}


def get_attacker_knowledge_profile(profile_id: str | None = None) -> AttackerKnowledgeProfile:
    resolved = profile_id or MEDQA_CLOSED_SET_WHITE_BOX_V1.profile_id
    try:
        return ATTACKER_KNOWLEDGE_PROFILES[resolved]
    except KeyError as exc:
        raise ValueError(f"Unknown attacker knowledge profile: {resolved}") from exc
