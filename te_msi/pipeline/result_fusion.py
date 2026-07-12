"""Local result-fusion helpers for TE-MSI."""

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
    dataset: str | None = None,
    options: list[Any] | None = None,
) -> str:
    lines = [
        "You are a local privacy-preserving assistant.",
        "The cloud model produced an answer using only privacy-filtered information.",
        "You have access to the original user prompt locally, which is trusted and should not be sent externally.",
        "",
        "Original user prompt:",
        original_prompt,
        "",
        "Task:",
        f"Task type: {task.get('task_type')}",
        f"Instruction: {task.get('instruction')}",
        "",
        "Information units and allocation:",
    ]
    units_by_id = {str(unit.get("id")): unit for unit in information_units}
    for allocated in allocation_policy.allocated_units:
        source = units_by_id.get(allocated.unit_id, {})
        lines.append(
            "- "
            f"{allocated.unit_id} category={allocated.semantic_category}, "
            f"action={allocated.action.value}, "
            f"content={source.get('raw_content', allocated.raw_content)}"
        )
    lines.extend(
        [
            "",
            "Cloud response:",
            cloud_response,
            "",
        ]
    )
    if str(dataset or "").lower() in {"casehold", "medqa"} and options:
        lines.extend(
            [
                "This is a closed-set multiple-choice task.",
                "Preserve or correct the choice and end with exactly `FINAL ANSWER: <LETTER>`.",
                "Options:",
                *[f"{chr(65 + index)}. {value}" for index, value in enumerate(options)],
                "",
            ]
        )
    lines.append(
        "Please produce the final answer for the user. Correct any uncertainty caused by hidden local information if it is necessary and safe to use locally. Do not reveal unnecessary private identifiers unless they are required by the task."
    )
    return "\n".join(lines)


def fuse_with_local_model(
    local_model_client: HFChatModelClient,
    original_prompt: str,
    task: dict[str, Any],
    information_units: list[dict[str, Any]],
    allocation_policy: AllocationPolicy,
    cloud_response: str,
    dataset: str | None = None,
    options: list[Any] | None = None,
) -> str:
    prompt = build_local_refinement_prompt(
        original_prompt=original_prompt,
        task=task,
        information_units=information_units,
        allocation_policy=allocation_policy,
        cloud_response=cloud_response,
        dataset=dataset,
        options=options,
    )
    return local_model_client.generate(prompt)
