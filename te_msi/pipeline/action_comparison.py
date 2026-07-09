"""Action comparison runner for predefined TE-MSI policies."""

from __future__ import annotations

from typing import Any

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.policy_library import BaseRulePolicy, build_policy_from_rule, get_default_policies
from te_msi.allocation.simple_exposure import compute_simple_exposure
from te_msi.allocation.schemas import AllocationPolicy, CloudObservation
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.pipeline.result_fusion import fuse_with_local_model
from te_msi.pipeline.te_msi_pipeline import (
    TE_MSI_THREAT_MODEL,
    build_minimal_cloud_request,
    parse_prompt_with_existing_pipeline,
    summarize_action_candidates,
)


READABLE_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "symptom": "Symptom",
    "negated_medical_history": "Medical history",
    "medical_history": "Medical history",
    "lab_result": "Laboratory result",
    "vital_sign": "Vital sign",
    "task_goal": "Task goal",
}


def build_readable_cloud_request(cloud_observation: CloudObservation, original_instruction: str) -> str:
    task = cloud_observation.task
    lines = [
        "You are a cloud LLM helping with a privacy-filtered task.",
        "",
        f"Task type: {task.get('task_type', '')}",
        f"Instruction: {original_instruction or task.get('instruction', '')}",
        "",
        "Use only the following visible information:",
        "",
    ]
    if cloud_observation.visible_information_units:
        for unit in cloud_observation.visible_information_units:
            category = str(unit.get("semantic_category", ""))
            label = READABLE_LABELS.get(category, category)
            lines.append(f"- {label}: {unit.get('content', '')}")
    else:
        lines.append("- No information units are visible to the cloud.")
    lines.extend(["", "Do not infer hidden identifiers. If information is insufficient, state uncertainty."])
    return "\n".join(lines)


def _select_policies(policy_names: list[str] | None) -> list[BaseRulePolicy]:
    policies = get_default_policies()
    if not policy_names:
        return policies
    wanted = set(policy_names)
    selected = [policy for policy in policies if policy.name in wanted]
    missing = wanted - {policy.name for policy in selected}
    if missing:
        raise ValueError(f"Unknown policy names: {', '.join(sorted(missing))}")
    return selected


def _action_distribution(policy: AllocationPolicy) -> dict[str, int]:
    counts = {"local": 0, "abstract": 0, "obfuscate": 0, "retain": 0}
    for unit in policy.allocated_units:
        counts[unit.action.value] = counts.get(unit.action.value, 0) + 1
    return counts


def _comparison_summary(policy_results: list[dict[str, Any]]) -> dict[str, Any]:
    policies = []
    for result in policy_results:
        exposure = result["simple_exposure"]["total_exposure"]
        policies.append(
            {
                "policy_name": result["policy_name"],
                "total_exposure": exposure,
                "num_visible_units": result["cloud_observation"]["metadata"]["num_visible_units"],
                "action_distribution": result["cloud_observation"]["metadata"]["actions"],
                "minimal_cloud_request_length": len(result["minimal_cloud_request"]),
                "cloud_response_length": len(result["cloud_response"]),
            }
        )
    sorted_names = [item["policy_name"] for item in sorted(policies, key=lambda item: item["total_exposure"])]
    return {
        "num_policies": len(policy_results),
        "policies": policies,
        "sorted_by_exposure": sorted_names,
        "lowest_exposure_policy": sorted_names[0] if sorted_names else None,
        "highest_exposure_policy": sorted_names[-1] if sorted_names else None,
    }


class ActionComparisonRunner:
    def __init__(
        self,
        checkpoint_dir: str,
        backbone_path: str,
        cloud_model_path: str,
        local_model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        debug_domain: bool = False,
        debug_calibration: bool = False,
        dry_run: bool = False,
        skip_local_refine: bool = False,
        run_cloud: bool = False,
        request_format: str = "minimal",
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.backbone_path = backbone_path
        self.cloud_model_path = cloud_model_path
        self.local_model_path = local_model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.debug_domain = debug_domain
        self.debug_calibration = debug_calibration
        self.dry_run = dry_run
        self.skip_local_refine = skip_local_refine
        self.run_cloud = run_cloud
        self.request_format = request_format

    def run(
        self,
        prompt: str,
        task_type: str,
        instruction: str,
        domain: str = "auto",
        policy_names: list[str] | None = None,
    ) -> dict[str, Any]:
        parsed = parse_prompt_with_existing_pipeline(
            prompt=prompt,
            task_type=task_type,
            instruction=instruction,
            checkpoint_dir=self.checkpoint_dir,
            backbone_path=self.backbone_path,
            device=self.device,
            domain=domain,
            debug_domain=self.debug_domain,
            debug_calibration=self.debug_calibration,
        )
        task = parsed["task"]
        units = parsed["information_units"]
        candidates = ActionCandidateGenerator().generate(units, task)
        policy_results: list[dict[str, Any]] = []
        selected_policies = _select_policies(policy_names)
        cloud_client = None
        if self.run_cloud and not self.dry_run and self.skip_local_refine:
            cloud_client = HFChatModelClient(self.cloud_model_path, device=self.device, torch_dtype=self.torch_dtype)
        try:
            for policy in selected_policies:
                allocation = build_policy_from_rule(policy, task, units, candidates)
                cloud_observation = CloudObservationBuilder().build(task, allocation.allocated_units)
                if self.request_format == "readable":
                    request = build_readable_cloud_request(cloud_observation, instruction)
                else:
                    request = build_minimal_cloud_request(cloud_observation, instruction)
                simple_exposure = compute_simple_exposure(allocation)
                if self.dry_run or not self.run_cloud:
                    # Dry-run is a pre-flight static check, not a cloud utility
                    # evaluation. It must not load cloud or local LLM weights.
                    cloud_response = "[DRY_RUN] Cloud inference skipped."
                    final_response = "[DRY_RUN] Local refinement skipped."
                else:
                    if cloud_client is not None:
                        cloud_response = cloud_client.generate(request)
                    else:
                        one_shot_cloud = HFChatModelClient(self.cloud_model_path, device=self.device, torch_dtype=self.torch_dtype)
                        try:
                            cloud_response = one_shot_cloud.generate(request)
                        finally:
                            one_shot_cloud.unload()
                    if self.skip_local_refine:
                        final_response = cloud_response
                    else:
                        local_client = HFChatModelClient(self.local_model_path, device=self.device, torch_dtype=self.torch_dtype)
                        try:
                            final_response = fuse_with_local_model(local_client, prompt, task, units, allocation, cloud_response)
                        finally:
                            local_client.unload()
                policy_results.append(
                    {
                        "policy_name": policy.name,
                        "allocation_policy": allocation.to_dict(),
                        "cloud_observation": cloud_observation.to_dict(),
                        "minimal_cloud_request": request,
                        "simple_exposure": simple_exposure,
                        "cloud_response": cloud_response,
                        "final_response": final_response,
                        "metadata": {
                            "request_format": self.request_format,
                            "dry_run": self.dry_run,
                            "run_cloud": self.run_cloud,
                            "skip_local_refine": self.skip_local_refine,
                            "action_distribution": _action_distribution(allocation),
                            "threat_model": dict(TE_MSI_THREAT_MODEL),
                        },
                    }
                )
        finally:
            if cloud_client is not None:
                cloud_client.unload()
        return {
            "task": task,
            "prompt": prompt,
            "information_units": units,
            "action_candidates_summary": summarize_action_candidates(candidates),
            "policy_results": policy_results,
            "comparison_summary": _comparison_summary(policy_results),
            "metadata": {
                "cloud_model_path": self.cloud_model_path,
                "local_model_path": self.local_model_path,
                "dry_run": self.dry_run,
                "run_cloud": self.run_cloud,
                "skip_local_refine": self.skip_local_refine,
                "request_format": self.request_format,
                "threat_model": dict(TE_MSI_THREAT_MODEL),
            },
        }
