"""First-version TE-MSI end-cloud cooperative inference pipeline."""

from __future__ import annotations

from typing import Any

from scripts.run_inference import run_dependency_inference
from te_msi.categories import normalize_information_units, summarize_category_normalization
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator
from te_msi.allocation.schemas import ActionCandidate, CloudObservation, TEMSIPipelineResult
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher, OperationalizePriorityQueueSearcher
from te_msi.allocation.utility_estimator import PlaceholderUtilityEstimator
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.pipeline.result_fusion import fuse_with_local_model


TE_MSI_THREAT_MODEL = {
    "local_trusted": True,
    "cloud_untrusted": True,
    "privacy_boundary": "cloud_observation_and_minimal_cloud_request",
    "final_response_may_use_local_private_info": True,
    "cloud_response_should_not_use_local_only_info": True,
}


def parse_prompt_with_existing_pipeline(
    prompt: str,
    task_type: str,
    instruction: str,
    checkpoint_dir: str,
    backbone_path: str,
    device: str = "cuda",
    domain: str = "auto",
    debug_domain: bool = False,
    debug_calibration: bool = False,
    model_manager: Any | None = None,
    iu_parser_obj: Any | None = None,
    strict_category_normalization: bool = False,
    max_unknown_category_rate: float = 0.01,
) -> dict[str, Any]:
    """Reuse the existing run_inference parser, router, dependency, and calibration flow."""
    return run_dependency_inference(
        prompt=prompt,
        task_type=task_type,
        instruction=instruction,
        checkpoint_dir=checkpoint_dir,
        backbone_path=backbone_path,
        device=device,
        domain=domain,
        debug_domain=debug_domain,
        debug_calibration=debug_calibration,
        model_manager=model_manager,
        iu_parser_obj=iu_parser_obj,
        strict_category_normalization=strict_category_normalization,
        max_unknown_category_rate=max_unknown_category_rate,
    )


def summarize_action_candidates(candidates: dict[str, list[ActionCandidate]]) -> dict[str, Any]:
    return {
        unit_id: {
            "num_candidates": len(unit_candidates),
            "actions": [candidate.action.value for candidate in unit_candidates],
        }
        for unit_id, unit_candidates in candidates.items()
    }


def build_minimal_cloud_request(
    cloud_observation: CloudObservation,
    original_instruction: str,
) -> str:
    task = cloud_observation.task
    lines = [
        "You are a cloud LLM helping with the following task.",
        "",
        "Task type:",
        str(task.get("task_type", "")),
        "",
        "Instruction:",
        original_instruction or str(task.get("instruction", "")),
        "",
        "You can only use the following visible information units. Some information may be abstracted or obfuscated for privacy.",
        "",
        "Visible information:",
    ]
    if cloud_observation.visible_information_units:
        for index, unit in enumerate(cloud_observation.visible_information_units, start=1):
            lines.append(f"{index}. [{unit.get('semantic_category')}] {unit.get('content')}")
    else:
        lines.append("No information units are visible to the cloud.")
    lines.extend(
        [
            "",
            "Please complete the task using only the visible information above. If critical information is missing, state the uncertainty and provide the best possible answer.",
        ]
    )
    return "\n".join(lines)


class TEMSIPipeline:
    def __init__(
        self,
        checkpoint_dir: str,
        backbone_path: str,
        cloud_model_path: str,
        local_model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        utility_threshold: float = 0.8,
        debug_domain: bool = False,
        debug_calibration: bool = False,
        dry_run: bool = False,
        skip_local_refine: bool = False,
        action_search_algorithm: str = "bootstrap",
        strict_category_normalization: bool = False,
        max_unknown_category_rate: float = 0.01,
    ) -> None:
        if action_search_algorithm not in {"bootstrap", "operationalize_pq"}:
            raise ValueError(f"Unknown action_search_algorithm: {action_search_algorithm}")
        self.checkpoint_dir = checkpoint_dir
        self.backbone_path = backbone_path
        self.cloud_model_path = cloud_model_path
        self.local_model_path = local_model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.utility_threshold = utility_threshold
        self.debug_domain = debug_domain
        self.debug_calibration = debug_calibration
        self.dry_run = dry_run
        self.skip_local_refine = skip_local_refine
        self.action_search_algorithm = action_search_algorithm
        self.strict_category_normalization = strict_category_normalization
        self.max_unknown_category_rate = max_unknown_category_rate
        if not 0.0 <= self.max_unknown_category_rate <= 1.0:
            raise ValueError("max_unknown_category_rate must be between 0 and 1")

    def run(
        self,
        prompt: str,
        task_type: str,
        instruction: str,
        domain: str = "auto",
    ) -> TEMSIPipelineResult:
        parsed = parse_prompt_with_existing_pipeline(
            prompt=prompt,
            task_type=task_type,
            instruction=instruction,
            checkpoint_dir=self.checkpoint_dir,
            backbone_path=self.backbone_path,
            device=self.device,
            domain=domain,
            strict_category_normalization=self.strict_category_normalization,
            max_unknown_category_rate=self.max_unknown_category_rate,
            debug_domain=self.debug_domain,
            debug_calibration=self.debug_calibration,
        )
        task = parsed["task"]
        units = normalize_information_units(
            parsed["information_units"],
            domain=task.get("domain"),
            task_type=task.get("task_type"),
            strict=self.strict_category_normalization,
            copy_units=True,
        )
        category_summary = summarize_category_normalization(units)
        utility_threshold = float(task.get("utility_threshold", self.utility_threshold) or self.utility_threshold)

        candidate_generator = ActionCandidateGenerator()
        candidates = candidate_generator.generate(units, task)
        searcher = (
            OperationalizePriorityQueueSearcher()
            if self.action_search_algorithm == "operationalize_pq"
            else BootstrapConstrainedActionSearcher()
        )
        exposure_estimator = PlaceholderExposureEstimator()
        utility_estimator = PlaceholderUtilityEstimator()
        policy = searcher.search(
            task=task,
            units=units,
            candidates=candidates,
            exposure_estimator=exposure_estimator,
            utility_estimator=utility_estimator,
            utility_threshold=utility_threshold,
        )
        cloud_observation = CloudObservationBuilder().build(task, policy.allocated_units)
        minimal_cloud_request = build_minimal_cloud_request(cloud_observation, instruction)

        if self.dry_run:
            # Dry-run is a pre-flight static check: it exercises parsing,
            # allocation, transforms, cloud observation, and request building
            # without loading cloud/local LLM weights or evaluating utility.
            cloud_response = "[DRY_RUN] Cloud inference skipped."
            final_response = "[DRY_RUN] Local refinement skipped."
        else:
            cloud_client = HFChatModelClient(
                self.cloud_model_path,
                device=self.device,
                torch_dtype=self.torch_dtype,
            )
            try:
                cloud_response = cloud_client.generate(minimal_cloud_request)
            finally:
                cloud_client.unload()
            if self.skip_local_refine:
                final_response = cloud_response
            else:
                local_client = HFChatModelClient(
                    self.local_model_path,
                    device=self.device,
                    torch_dtype=self.torch_dtype,
                )
                try:
                    final_response = fuse_with_local_model(
                        local_model_client=local_client,
                        original_prompt=prompt,
                        task=task,
                        information_units=units,
                        allocation_policy=policy,
                        cloud_response=cloud_response,
                    )
                finally:
                    local_client.unload()

        return TEMSIPipelineResult(
            task=task,
            prompt=prompt,
            information_units=units,
            action_candidates_summary=summarize_action_candidates(candidates),
            allocation_policy=policy.to_dict(),
            cloud_observation=cloud_observation.to_dict(),
            minimal_cloud_request=minimal_cloud_request,
            cloud_response=cloud_response,
            final_response=final_response,
            metadata={
                "category_normalization_summary": category_summary,
                "cloud_model_path": self.cloud_model_path,
                "local_model_path": self.local_model_path,
                "dry_run": self.dry_run,
                "skip_local_refine": self.skip_local_refine,
                "threat_model": dict(TE_MSI_THREAT_MODEL),
            },
        )
