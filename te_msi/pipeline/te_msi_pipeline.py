"""First-version TE-MSI end-cloud cooperative inference pipeline."""

from __future__ import annotations

from typing import Any
import warnings

from te_msi.categories import normalize_information_units, summarize_category_normalization
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.cloud_observation import MinimalCloudBoundaryMaterializer
from te_msi.allocation.exposure_estimator import RequestBoundFastTIEExposureEstimator
from te_msi.allocation.schemas import (
    ActionCandidate, AllocationPolicy, CloudObservation, MSIStatus, TEMSIPipelineResult,
)
from te_msi.allocation.msi_representation import materialize_msi_representation
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher, OperationalizePriorityQueueSearcher
from te_msi.allocation.utility_estimator import DependencyCoverageUtilityEstimator, OfflineUtilitySurrogate
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import build_runtime_fast_tie_config, frozen_fast_tie_metadata, load_fast_tie_config
from te_msi.pipeline.runtime import build_cloud_client, build_local_client
from te_msi.pipeline.request_builder import CloudRequestBuilder, RequestMode
from te_msi.pipeline.request_emission import CloudRequestArtifact, enforce_cloud_boundary_consistency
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
    from te_msi.pipeline.dependency_inference import run_dependency_inference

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
    *,
    allocation_policy: AllocationPolicy | None = None,
    return_manifest: bool = False,
) -> str | CloudRequestArtifact:
    """Deprecated compatibility wrapper for the canonical minimal builder."""

    del original_instruction
    warnings.warn(
        "build_minimal_cloud_request() is deprecated; use "
        "CloudRequestBuilder.build().",
        DeprecationWarning,
        stacklevel=2,
    )
    if allocation_policy is None:
        if return_manifest:
            raise ValueError("allocation_policy is required when return_manifest=True")
        return cloud_observation.request_text
    artifact = CloudRequestBuilder().build(
        task=cloud_observation.task,
        allocated_units=allocation_policy.allocated_units,
        mode=RequestMode.MINIMAL,
        strict_validation=True,
    )
    return artifact if return_manifest else artifact.request_text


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
        fast_tie_config_path: str | None = None,
        recoverability_mode: str = "request_aware_v2",
        recoverability_total_component: str = "residual_over_direct",
        local_exposure_mode: str = "boundary_aware",
        recoverability_calibration_path: str | None = None,
        recoverability_attacker_profile_id: str = "medqa_closed_set_white_box_v1",
        enable_exposure_embeddings: bool = True,
        embedding_model_path: str | None = None,
        semantic_backend_mode: str = "auto",
        semantic_device: str = "cpu",
        strict_real_semantic_backend: bool = False,
        semantic_local_files_only: bool = True,
        exposure_aggregation_level: str = "entity",
        strict_request_aware_recoverability: bool = False,
        cloud_backend: str = "hf",
        cloud_model: str = "gpt-4.1-nano",
        cloud_api_key_env: str = "OPENAI_API_KEY",
        cloud_base_url: str | None = None,
        cloud_response_cache: str | None = None,
        cloud_thinking_mode: str = "auto",
        cloud_thinking_parameter: str = "thinking",
        cloud_max_tokens: int = 256,
        cloud_temperature: float = 0.0,
        cloud_timeout: float = 180.0,
        cloud_max_retries: int = 2,
        cloud_enforce_model_identity: bool = False,
        cloud_max_new_tokens: int = 512,
        local_max_new_tokens: int = 512,
        load_in_4bit: bool = False,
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
        self.fast_tie_config_path = fast_tie_config_path
        self.recoverability_mode = recoverability_mode
        self.recoverability_total_component = recoverability_total_component
        self.local_exposure_mode = local_exposure_mode
        self.recoverability_calibration_path = recoverability_calibration_path
        self.recoverability_attacker_profile_id = recoverability_attacker_profile_id
        self.enable_exposure_embeddings = enable_exposure_embeddings
        self.embedding_model_path = embedding_model_path
        self.semantic_backend_mode = semantic_backend_mode
        self.semantic_device = semantic_device
        self.strict_real_semantic_backend = strict_real_semantic_backend
        self.semantic_local_files_only = semantic_local_files_only
        self.exposure_aggregation_level = exposure_aggregation_level
        self.strict_request_aware_recoverability = strict_request_aware_recoverability
        self.cloud_backend = cloud_backend
        self.cloud_model = cloud_model
        self.cloud_api_key_env = cloud_api_key_env
        self.cloud_base_url = cloud_base_url
        self.cloud_response_cache = cloud_response_cache
        self.cloud_thinking_mode = cloud_thinking_mode
        self.cloud_thinking_parameter = cloud_thinking_parameter
        self.cloud_max_tokens = cloud_max_tokens
        self.cloud_temperature = cloud_temperature
        self.cloud_timeout = cloud_timeout
        self.cloud_max_retries = cloud_max_retries
        self.cloud_enforce_model_identity = cloud_enforce_model_identity
        self.cloud_max_new_tokens = cloud_max_new_tokens
        self.local_max_new_tokens = local_max_new_tokens
        self.load_in_4bit = load_in_4bit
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
        frozen_fast_tie_config = load_fast_tie_config(self.fast_tie_config_path)
        fast_tie_config = build_runtime_fast_tie_config(
            frozen_fast_tie_config,
            recoverability_mode=self.recoverability_mode,
            recoverability_total_component=self.recoverability_total_component,
            local_exposure_mode=self.local_exposure_mode,
            recoverability_calibration_path=self.recoverability_calibration_path,
            recoverability_attacker_profile_id=self.recoverability_attacker_profile_id,
            enable_semantic_embeddings=self.enable_exposure_embeddings,
            embedding_model_path=self.embedding_model_path,
            semantic_backend_mode=self.semantic_backend_mode,
            semantic_device=self.semantic_device,
            strict_real_semantic_backend=self.strict_real_semantic_backend,
            semantic_local_files_only=self.semantic_local_files_only,
            exposure_aggregation_level=self.exposure_aggregation_level,
            strict_request_aware_recoverability=self.strict_request_aware_recoverability,
        )
        fast_tie_estimator = FastTIEEstimator(fast_tie_config)

        boundary_materializer = MinimalCloudBoundaryMaterializer()
        exposure_estimator = RequestBoundFastTIEExposureEstimator(
            fast_tie_estimator,
            task,
            units,
            boundary_materializer,
        )
        utility_estimator = (
            OfflineUtilitySurrogate()
            if self.dry_run else DependencyCoverageUtilityEstimator()
        )
        outcome = searcher.search_outcome(
            task=task,
            units=units,
            candidates=candidates,
            exposure_estimator=exposure_estimator,
            utility_estimator=utility_estimator,
            utility_threshold=utility_threshold,
        )
        policy = outcome.selected_policy
        artifact, cloud_observation = boundary_materializer.materialize(
            task=task,
            policy=policy,
        )
        exposure_details = policy.exposure.details if policy.exposure is not None else {}
        minimal_cloud_request = artifact.request_text
        emission_manifest = [record.to_dict() for record in artifact.emission_manifest]
        if str(exposure_details.get("minimal_cloud_request") or "") != minimal_cloud_request:
            raise RuntimeError("Selected policy artifact differs from its Fast-TIE request")
        boundary_report = enforce_cloud_boundary_consistency(
            policy, cloud_observation, minimal_cloud_request, artifact.emission_manifest,
        )
        utility_request = str((policy.utility.details if policy.utility else {}).get("minimal_cloud_request") or "")
        if utility_request != minimal_cloud_request:
            raise RuntimeError("Utility and Fast-TIE did not evaluate the same final cloud request")

        if outcome.feasible:
            msi_representation = materialize_msi_representation(
                outcome=outcome,
                cloud_observation=cloud_observation,
                utility_threshold=utility_threshold,
                request_artifact=artifact,
            ).to_dict()
            selected_policy_role = "msi_policy"
        else:
            msi_representation = None
            selected_policy_role = (
                "best_effort_fallback"
                if outcome.status is MSIStatus.INFEASIBLE
                else "unevaluated_policy"
            )

        if self.dry_run:
            # Dry-run is a pre-flight static check: it exercises parsing,
            # allocation, transforms, cloud observation, and request building
            # without loading cloud/local LLM weights or evaluating utility.
            cloud_response = "[DRY_RUN] Cloud inference skipped."
            final_response = "[DRY_RUN] Local refinement skipped."
        else:
            cloud_client = build_cloud_client(
                backend=self.cloud_backend,
                model_path=self.cloud_model_path,
                model=self.cloud_model,
                api_key_env=self.cloud_api_key_env,
                base_url=self.cloud_base_url,
                device=self.device,
                torch_dtype=self.torch_dtype,
                max_new_tokens=self.cloud_max_new_tokens,
                max_tokens=self.cloud_max_tokens,
                temperature=self.cloud_temperature,
                timeout=self.cloud_timeout,
                max_retries=self.cloud_max_retries,
                response_cache_path=self.cloud_response_cache,
                thinking_mode=self.cloud_thinking_mode,
                thinking_parameter=self.cloud_thinking_parameter,
                enforce_model_identity=self.cloud_enforce_model_identity,
                load_in_4bit=self.load_in_4bit,
            )
            cloud_diagnostics = None
            local_diagnostics = None
            try:
                # Last fail-closed check immediately before the only outbound
                # cloud operation in the main pipeline.
                enforce_cloud_boundary_consistency(
                    policy, cloud_observation, minimal_cloud_request, artifact.emission_manifest,
                )
                cloud_response = cloud_client.generate(minimal_cloud_request)
                diagnostics_fn = getattr(cloud_client, "diagnostics", None)
                cloud_diagnostics = diagnostics_fn() if diagnostics_fn else {
                    "backend": "hf",
                    "model_path": self.cloud_model_path,
                    "generate_count": getattr(cloud_client, "generate_count", None),
                }
            finally:
                cloud_client.unload()
            if self.skip_local_refine:
                final_response = cloud_response
            else:
                local_client = build_local_client(
                    model_path=self.local_model_path,
                    device=self.device,
                    torch_dtype=self.torch_dtype,
                    max_new_tokens=self.local_max_new_tokens,
                    load_in_4bit=self.load_in_4bit,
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
                    local_diagnostics = {
                        "backend": "hf",
                        "model_path": self.local_model_path,
                        "generate_count": getattr(local_client, "generate_count", None),
                    }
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
            request_emission_manifest=emission_manifest,
            request_emission_consistency=boundary_report.to_dict(),
            msi_status=outcome.status.value,
            msi_representation=msi_representation,
            search_outcome=outcome.to_dict(),
            selected_policy_role=selected_policy_role,
            fallback_policy=outcome.fallback_policy.to_dict() if outcome.fallback_policy else None,
            cloud_response=cloud_response,
            final_response=final_response,
            metadata={
                "category_normalization_summary": category_summary,
                "cloud_model_path": self.cloud_model_path,
                "local_model_path": self.local_model_path,
                "dry_run": self.dry_run,
                "utility_estimator": (policy.utility.details if policy.utility else {}).get("estimator"),
                "utility_is_surrogate": bool((policy.utility.details if policy.utility else {}).get("is_surrogate")),
                "is_msi_representation": outcome.feasible,
                "selected_policy_role": selected_policy_role,
                "msi_reason": (
                    "end_task_utility_not_available"
                    if outcome.status is MSIStatus.UNEVALUATED else None
                ),
                "request_sha256": artifact.request_hash,
                "cloud_request_artifact": artifact.to_dict(),
                "fast_tie_config": frozen_fast_tie_metadata(frozen_fast_tie_config),
                "fast_tie_runtime_options": {
                    "recoverability_mode": fast_tie_config.recoverability_mode,
                    "recoverability_total_component": fast_tie_config.recoverability_total_component,
                    "local_exposure_mode": fast_tie_config.resolved_local_exposure_mode(),
                    "recoverability_calibration_path": fast_tie_config.recoverability_calibration_path,
                    "recoverability_attacker_profile_id": fast_tie_config.recoverability_attacker_profile_id,
                    "enable_exposure_embeddings": fast_tie_config.enable_semantic_embeddings,
                    "embedding_model_path": fast_tie_config.embedding_model_path,
                    "semantic_backend_mode": fast_tie_config.semantic_backend_mode,
                    "semantic_device": fast_tie_config.semantic_device,
                    "strict_real_semantic_backend": fast_tie_config.strict_real_semantic_backend,
                    "semantic_local_files_only": fast_tie_config.semantic_local_files_only,
                    "exposure_aggregation_level": fast_tie_config.exposure_aggregation_level,
                },
                "skip_local_refine": self.skip_local_refine,
                "cloud_backend": self.cloud_backend,
                "cloud_model": self.cloud_model,
                "cloud_diagnostics": cloud_diagnostics if not self.dry_run else None,
                "local_diagnostics": local_diagnostics if not self.dry_run else None,
                "threat_model": dict(TE_MSI_THREAT_MODEL),
            },
        )
