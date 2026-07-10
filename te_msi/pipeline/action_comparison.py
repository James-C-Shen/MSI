"""Action comparison runner for predefined TE-MSI policies."""

from __future__ import annotations

from typing import Any

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.policy_library import (
    IDENTITY_CATEGORIES,
    BaseRulePolicy,
    build_policy_from_rule,
    get_default_policies,
)
from te_msi.allocation.simple_exposure import compute_simple_exposure
from te_msi.allocation.schemas import AllocationPolicy, CloudObservation
from te_msi.pipeline.model_client import HFChatModelClient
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

NEGATION_MARKERS = ("no", "not", "without", "absent", "negative", "denies", "denied")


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


def _normalized_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def get_cloud_boundary_text(policy_result: dict[str, Any]) -> str:
    """Return only content that crosses or is produced at the cloud boundary."""
    observation = policy_result.get("cloud_observation", {})
    visible_units = observation.get("visible_information_units", [])
    values = [str(unit.get("content", "")) for unit in visible_units]
    values.append(str(policy_result.get("minimal_cloud_request", "")))
    values.append(str(policy_result.get("cloud_response", "")))
    return "\n".join(values)


def identity_visible_to_cloud(policy_result: dict[str, Any]) -> bool:
    """Detect whether an allocated identity value appears at the cloud boundary."""
    boundary = _normalized_text(get_cloud_boundary_text(policy_result))
    allocated_units = policy_result.get("allocation_policy", {}).get("allocated_units", [])
    for unit in allocated_units:
        if str(unit.get("semantic_category", "")) not in IDENTITY_CATEGORIES:
            continue
        identity = _normalized_text(unit.get("raw_content"))
        if identity and identity in boundary:
            return True
    return False


def negated_history_preservation_issues(policy_result: dict[str, Any]) -> list[str]:
    """Explain any cloud-visible negated history that lost its original negation."""
    allocated_units = policy_result.get("allocation_policy", {}).get("allocated_units", [])
    visible_units = {
        str(unit.get("id", "")): unit
        for unit in policy_result.get("cloud_observation", {}).get("visible_information_units", [])
    }
    request = _normalized_text(policy_result.get("minimal_cloud_request"))
    issues: list[str] = []
    for unit in allocated_units:
        if unit.get("semantic_category") != "negated_medical_history" or not unit.get("visible_to_cloud"):
            continue
        unit_id = str(unit.get("unit_id", ""))
        raw = _normalized_text(unit.get("raw_content"))
        transformed = _normalized_text(unit.get("transformed_content"))
        visible = _normalized_text(visible_units.get(unit_id, {}).get("content"))
        if not transformed or transformed == "[obfuscated negated_medical_history]":
            issues.append(f"{unit_id}: negated history was replaced by an empty or generic placeholder")
            continue
        if raw and raw not in transformed:
            issues.append(f"{unit_id}: transformed content does not preserve the original negated phrase")
        if not any(marker in transformed.split() for marker in NEGATION_MARKERS):
            issues.append(f"{unit_id}: transformed content has no explicit negation marker")
        if raw and raw not in visible:
            issues.append(f"{unit_id}: cloud observation does not preserve the negated phrase")
        if raw and raw not in request:
            issues.append(f"{unit_id}: minimal cloud request does not preserve the negated phrase")
    return issues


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
                "identity_visible_to_cloud": identity_visible_to_cloud(result),
                "negated_history_preserved": not negated_history_preservation_issues(result),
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
        skip_local_refine: bool = True,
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
        self.dry_run = bool(dry_run or not run_cloud)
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
        if self.run_cloud and not self.dry_run and not self.skip_local_refine:
            raise ValueError(
                "Action comparison is cloud-only and does not run local refinement; "
                "set skip_local_refine=True."
            )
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
        cloud_generate_calls = 0
        if self.run_cloud and not self.dry_run:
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
                    if cloud_client is None:
                        raise RuntimeError("Cloud client was not initialized for real comparison")
                    cloud_response = cloud_client.generate(request)
                    cloud_generate_calls += 1
                    final_response = cloud_response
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
        model_loading = {
            "cloud_model_loaded": cloud_generate_calls > 0,
            "local_model_loaded": False,
            "cloud_model_reused_across_policies": cloud_client is not None and cloud_generate_calls > 1,
            "cloud_client_instances": 1 if cloud_client is not None else 0,
            "cloud_generate_calls": cloud_generate_calls,
        }
        for result in policy_results:
            result["metadata"]["model_loading"] = dict(model_loading)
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
                "selected_policies": [policy.name for policy in selected_policies],
                "model_loading": model_loading,
                "threat_model": dict(TE_MSI_THREAT_MODEL),
            },
        }
