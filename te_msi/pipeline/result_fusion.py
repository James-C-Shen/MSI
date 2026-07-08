"""Local post-processing and result fusion.

The local refiner has access to the original prompt, all information units,
the allocation policy, and the cloud response. It produces the final user-facing
answer by resolving cloud uncertainty using trusted local information.
"""

from __future__ import annotations

from typing import Any

from te_msi.allocation.schemas import AllocationPolicy
from te_msi.pipeline.model_client import HFChatModelClient


def build_local_refinement_prompt(
    original_prompt: str,
    task: dict[str, Any],
    information_units: list[dict[str, Any]],
    allocation_policy: AllocationPolicy,
    cloud_response: str,
) -> str:
    """Build the refinement prompt for the local Qwen model.

    The local model sees everything (it is trusted) and merges the
    privacy-filtered cloud answer with local-only information.
    """
    task_type = task.get("task_type", task.get("type", "unknown"))
    instruction = task.get("instruction", "")

    # Build an IU allocation summary
    iu_lines: list[str] = []
    for au in allocation_policy.allocated_units:
        content_preview = (
            au.transformed_content
            if au.transformed_content
            else au.raw_content
        )
        # Truncate long content for readability
        if len(content_preview) > 120:
            content_preview = content_preview[:117] + "..."
        iu_lines.append(
            f"- {au.unit_id}: category={au.semantic_category}, "
            f"action={au.action.value}, content=\"{content_preview}\""
        )

    iu_summary = "\n".join(iu_lines) if iu_lines else "(none)"

    prompt = f"""You are a local privacy-preserving assistant. The cloud model produced an answer using only privacy-filtered information. You have access to the original user prompt locally, which is trusted and should not be sent externally.

Original user prompt:
{original_prompt}

Task type: {task_type}
Instruction: {instruction}

Information units and allocation:
{iu_summary}

Cloud response:
{cloud_response}

Please produce the final answer for the user. Correct any uncertainty caused by hidden local information if it is necessary and safe to use locally. Do not reveal unnecessary private identifiers unless they are required by the task."""

    return prompt


def fuse_with_local_model(
    local_model_client: HFChatModelClient,
    original_prompt: str,
    task: dict[str, Any],
    information_units: list[dict[str, Any]],
    allocation_policy: AllocationPolicy,
    cloud_response: str,
) -> str:
    """Run local refinement and return the final fused response."""
    refinement_prompt = build_local_refinement_prompt(
        original_prompt=original_prompt,
        task=task,
        information_units=information_units,
        allocation_policy=allocation_policy,
        cloud_response=cloud_response,
    )
    return local_model_client.generate(refinement_prompt)
