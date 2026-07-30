"""Runtime adapters for real Fast-TIE and cloud utility action search."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from te_msi.allocation.cloud_observation import SourceReconstructedCloudBoundaryMaterializer
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.actions import InformationAction
from te_msi.allocation.policy_library import AllDisclosePolicy, build_policy_from_rule
from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, ExposureEstimate, UtilityEstimate
from te_msi.allocation.utility_estimator import BaseUtilityEstimator
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.pipeline.request_emission import enforce_cloud_boundary_consistency
from te_msi.pipeline.result_fusion import fuse_with_local_model
from te_msi.utility.cache import JSONLCache


def policy_state_key(policy: AllocationPolicy) -> str:
    action_map = {unit.unit_id: unit.action.value for unit in policy.allocated_units}
    encoded = json.dumps(action_map, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class FastTIESearchExposureEstimator(BaseExposureEstimator):
    """Expose the full Fast-TIE estimator through the allocation interface."""

    def __init__(
        self,
        estimator: FastTIEEstimator,
        task: dict[str, Any],
        information_units: list[dict[str, Any]],
        original_prompt: str,
        instruction: str,
        dataset: str | None = None,
        options: list[Any] | None = None,
    ) -> None:
        self.estimator = estimator
        self.task = task
        self.information_units = information_units
        self.original_prompt = original_prompt
        self.instruction = instruction
        self.dataset = dataset
        self.options = options or []
        self.boundary_materializer = SourceReconstructedCloudBoundaryMaterializer(
            original_prompt=original_prompt,
            dataset=dataset,
            options=self.options,
        )
        self.calls = 0
        self.boundary_calls = 0
        self.boundary_seconds = 0.0
        self.estimate_seconds = 0.0

    def materialize_boundary(
        self,
        task: dict[str, Any],
        policy: AllocationPolicy,
    ) -> tuple[Any, CloudObservation]:
        started = time.perf_counter()
        try:
            return self.boundary_materializer.materialize(task=task, policy=policy)
        finally:
            self.boundary_calls += 1
            self.boundary_seconds += time.perf_counter() - started

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> ExposureEstimate:
        started = time.perf_counter()
        try:
            request = cloud_observation.request_text
            boundary = enforce_cloud_boundary_consistency(
                policy, cloud_observation, request, cloud_observation.emission_manifest,
            )
            result = self.estimator.estimate(
                task=self.task,
                information_units=self.information_units,
                allocation_policy=policy,
                cloud_observation=cloud_observation,
                minimal_cloud_request=request,
                emission_manifest=cloud_observation.emission_manifest,
            )
            self.calls += 1
            return ExposureEstimate(
                total_exposure=float(result.total_exposure),
                details={
                    "fast_tie": result.to_dict(),
                    "minimal_cloud_request": request,
                    "request_hash": cloud_observation.request_hash,
                    "request_mode": cloud_observation.request_mode,
                    "request_emission_manifest": [
                        record.to_dict() for record in cloud_observation.emission_manifest
                    ],
                    "request_emission_consistency": boundary.to_dict(),
                },
            )
        finally:
            self.estimate_seconds += time.perf_counter() - started

    def diagnostics(self) -> dict[str, float | int]:
        return {
            "calls": self.calls,
            "estimate_seconds": self.estimate_seconds,
            "boundary_calls": self.boundary_calls,
            "boundary_seconds": self.boundary_seconds,
        }


class CloudSearchUtilityEstimator(BaseUtilityEstimator):
    """Generate one cloud answer and evaluate dataset utility for each state."""

    def __init__(
        self,
        row: dict[str, Any],
        cloud_client: Any,
        reference_response: str = "",
        open_judge: OperationalizeOpenUtilityJudge | None = None,
        local_client: Any | None = None,
        original_prompt: str = "",
        task: dict[str, Any] | None = None,
        information_units: list[dict[str, Any]] | None = None,
        dataset: str | None = None,
        options: list[Any] | None = None,
        failure_aware_repair: bool = False,
        repair_utility_threshold: float = 0.8,
        phase2_refine_min_redact_rate: float = 0.0,
        max_phase2_refiner_calls_per_item: int = 0,
    ) -> None:
        if not 0.0 <= float(repair_utility_threshold) <= 1.0:
            raise ValueError("repair_utility_threshold must be in [0, 1]")
        if not 0.0 <= float(phase2_refine_min_redact_rate) <= 1.0:
            raise ValueError("phase2_refine_min_redact_rate must be in [0, 1]")
        if int(max_phase2_refiner_calls_per_item) < 0:
            raise ValueError("max_phase2_refiner_calls_per_item cannot be negative")
        self.row = row
        self.cloud_client = cloud_client
        self.reference_response = reference_response
        self.open_judge = open_judge
        self.local_client = local_client
        self.original_prompt = original_prompt
        self.task = task or row.get("task") or {}
        self.information_units = information_units or row.get("information_units") or []
        self.dataset = str(dataset or row.get("dataset", "")).lower()
        self.options = options or list((row.get("gold") or {}).get("options") or [])
        self.cache: dict[str, UtilityEstimate] = {}
        self.response_cache: dict[str, tuple[str, str]] = {}
        self.failure_aware_repair = bool(failure_aware_repair)
        self.repair_utility_threshold = float(repair_utility_threshold)
        self.phase2_refine_min_redact_rate = float(phase2_refine_min_redact_rate)
        self.max_phase2_refiner_calls_per_item = int(max_phase2_refiner_calls_per_item)
        self.cloud_calls = 0
        self.cache_hits = 0
        self.persistent_cache_hits = 0
        self.response_cache_hits = 0
        self.local_refine_calls = 0
        self.cloud_generation_seconds = 0.0
        self.local_refinement_seconds = 0.0
        self.utility_evaluation_seconds = 0.0
        self.estimate_seconds = 0.0
        self.failure_aware_refiner_calls = 0
        self.failure_aware_repair_successes = 0
        self.failure_aware_skipped_baseline_pass = 0
        self.failure_aware_skipped_low_redact = 0
        self.failure_aware_skipped_budget = 0

    @staticmethod
    def _redact_equivalent_rate(policy: AllocationPolicy) -> tuple[float, int, int]:
        """Return the protected rate over the complete baseline-PII denominator."""
        baseline_entities = [
            unit for unit in policy.allocated_units
            if bool((unit.metadata.get("source_unit") or {}).get("metadata", {}).get("baseline_entity"))
        ]
        denominator_units = baseline_entities or list(policy.allocated_units)
        denominator = len(denominator_units)
        protected = sum(
            unit.action in {InformationAction.LOCAL, InformationAction.OBFUSCATE}
            for unit in denominator_units
        )
        return (protected / denominator if denominator else 0.0, protected, denominator)

    def seed_response(self, policy: AllocationPolicy, response: str, request: str) -> None:
        self.response_cache[policy_state_key(policy)] = (response, request)
        self.request_response_cache[self._request_key(request)] = response

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        started = time.perf_counter()
        key = policy_state_key(policy)
        if key in self.cache:
            self.cache_hits += 1
            self.estimate_seconds += time.perf_counter() - started
            return self.cache[key]
        exposure_details = policy.exposure.details if policy.exposure is not None else {}
        request = str(exposure_details.get("minimal_cloud_request", ""))
        if not request:
            raise ValueError("Fast-TIE exposure evaluation must run before cloud utility evaluation")
        if cloud_observation.request_text != request:
            raise ValueError("Cloud utility and Fast-TIE must use the same CloudRequestArtifact")
        boundary = exposure_details.get("request_emission_consistency")
        if not isinstance(boundary, dict) or not boundary.get("valid"):
            raise ValueError("Cloud utility requires a boundary-validated Fast-TIE request")
        seeded = self.response_cache.get(key)
        if seeded is not None:
            self.response_cache_hits += 1
            response, seeded_request = seeded
            request = seeded_request or request
        else:
            cloud_started = time.perf_counter()
            response = self.cloud_client.generate(request)
            self.cloud_generation_seconds += time.perf_counter() - cloud_started
            self.cloud_calls += 1
        evaluation_started = time.perf_counter()
        baseline_evaluation = evaluate_dataset_utility(
            self.row,
            response,
            reference_response=self.reference_response,
            open_judge=self.open_judge,
        )
        self.utility_evaluation_seconds += time.perf_counter() - evaluation_started
        baseline_utility = float(baseline_evaluation["utility"])
        baseline_pass = baseline_utility >= self.repair_utility_threshold
        final_response = response
        evaluation = baseline_evaluation
        refiner_called = False
        refiner_skip_reason = "local_refiner_disabled"
        redact_rate, protected_count, pii_denominator = self._redact_equivalent_rate(policy)

        if self.local_client is not None and not self.failure_aware_repair:
            refiner_called = True
            refiner_skip_reason = "legacy_always_refine"
            local_started = time.perf_counter()
            final_response = fuse_with_local_model(
                local_model_client=self.local_client,
                original_prompt=self.original_prompt or str(self.row.get("prompt", "")),
                task=self.task,
                information_units=self.information_units,
                allocation_policy=policy,
                cloud_response=response,
                dataset=self.dataset,
                options=self.options,
            )
            self.local_refinement_seconds += time.perf_counter() - local_started
            self.local_refine_calls += 1
            evaluation_started = time.perf_counter()
            evaluation = evaluate_dataset_utility(
                self.row,
                final_response,
                reference_response=self.reference_response,
                open_judge=self.open_judge,
            )
            self.utility_evaluation_seconds += time.perf_counter() - evaluation_started
        elif self.local_client is not None:
            if baseline_pass:
                self.failure_aware_skipped_baseline_pass += 1
                refiner_skip_reason = "baseline_utility_passed"
            elif redact_rate < self.phase2_refine_min_redact_rate:
                self.failure_aware_skipped_low_redact += 1
                refiner_skip_reason = "below_redact_gate"
            elif (
                self.max_phase2_refiner_calls_per_item
                and self.failure_aware_refiner_calls >= self.max_phase2_refiner_calls_per_item
            ):
                self.failure_aware_skipped_budget += 1
                refiner_skip_reason = "refiner_budget_exhausted"
            else:
                refiner_called = True
                refiner_skip_reason = "called"
                self.failure_aware_refiner_calls += 1
                local_started = time.perf_counter()
                final_response = fuse_with_local_model(
                    local_model_client=self.local_client,
                    original_prompt=self.original_prompt or str(self.row.get("prompt", "")),
                    task=self.task,
                    information_units=self.information_units,
                    allocation_policy=policy,
                    cloud_response=response,
                    dataset=self.dataset,
                    options=self.options,
                )
                self.local_refinement_seconds += time.perf_counter() - local_started
                self.local_refine_calls += 1
                evaluation_started = time.perf_counter()
                evaluation = evaluate_dataset_utility(
                    self.row,
                    final_response,
                    reference_response=self.reference_response,
                    open_judge=self.open_judge,
                )
                self.utility_evaluation_seconds += time.perf_counter() - evaluation_started

        repair_success = bool(
            self.failure_aware_repair
            and refiner_called
            and not baseline_pass
            and float(evaluation["utility"]) >= self.repair_utility_threshold
        )
        if repair_success:
            self.failure_aware_repair_successes += 1
        estimate = UtilityEstimate(
            utility=float(evaluation["utility"]),
            details={
                "estimator": str(evaluation.get("estimator") or "operationalize_end_task_utility"),
                "is_end_task_utility": True,
                "utility_evidence_type": (
                    "official_end_task_metric"
                    if self.dataset in {"medqa", "casehold"}
                    else "reference_based_llm_judge"
                ),
                "evaluation": evaluation,
                "baseline_evaluation": baseline_evaluation,
                "baseline_utility": baseline_utility,
                "baseline_utility_pass": baseline_pass,
                "cloud_response": response,
                "final_response": final_response,
                "local_refined": refiner_called,
                "refiner_called": refiner_called,
                "refiner_skip_reason": refiner_skip_reason,
                "refiner_changed_answer": final_response != response,
                "repair_success": repair_success,
                "redact_equivalent_rate": redact_rate,
                "redact_equivalent_count": protected_count,
                "full_pii_denominator": pii_denominator,
                "minimal_cloud_request": request,
                "state_key": key,
            },
        )
        self.cache[key] = estimate
        self.estimate_seconds += time.perf_counter() - started
        return estimate

    def diagnostics(self) -> dict[str, Any]:
        return {
            "cloud_calls": self.cloud_calls,
            "local_refine_calls": self.local_refine_calls,
            "failure_aware_repair": self.failure_aware_repair,
            "repair_utility_threshold": self.repair_utility_threshold,
            "phase2_refine_min_redact_rate": self.phase2_refine_min_redact_rate,
            "max_phase2_refiner_calls_per_item": self.max_phase2_refiner_calls_per_item,
            "failure_aware_refiner_calls": self.failure_aware_refiner_calls,
            "failure_aware_repair_successes": self.failure_aware_repair_successes,
            "failure_aware_skipped_baseline_pass": self.failure_aware_skipped_baseline_pass,
            "failure_aware_skipped_low_redact": self.failure_aware_skipped_low_redact,
            "failure_aware_skipped_budget": self.failure_aware_skipped_budget,
            "cache_hits": self.cache_hits,
            "persistent_cache_hits": self.persistent_cache_hits,
            "response_cache_hits": self.response_cache_hits,
            "request_response_cache_hits": self.request_response_cache_hits,
            "cache_entries": len(self.cache),
            "seeded_responses": len(self.response_cache),
            "timing": {
                "estimate_seconds": self.estimate_seconds,
                "cloud_generation_seconds": self.cloud_generation_seconds,
                "local_refinement_seconds": self.local_refinement_seconds,
                "utility_evaluation_seconds": self.utility_evaluation_seconds,
            },
        }


def build_all_disclose_reference(
    row: dict[str, Any],
    candidates: dict[str, list[Any]],
    cloud_client: Any,
    task_override: dict[str, Any] | None = None,
    units_override: list[dict[str, Any]] | None = None,
    dataset_override: str | None = None,
    options_override: list[Any] | None = None,
) -> tuple[str, AllocationPolicy, CloudObservation, str]:
    policy, observation, request = build_all_disclose_boundary(
        row,
        candidates,
        task_override=task_override,
        units_override=units_override,
        dataset_override=dataset_override,
        options_override=options_override,
    )
    response = cloud_client.generate(request)
    return response, policy, observation, request


def build_all_disclose_boundary(
    row: dict[str, Any],
    candidates: dict[str, list[Any]],
    task_override: dict[str, Any] | None = None,
    units_override: list[dict[str, Any]] | None = None,
    dataset_override: str | None = None,
    options_override: list[Any] | None = None,
) -> tuple[AllocationPolicy, CloudObservation, str]:
    """Materialize the All-Disclose request without calling the cloud model.

    Paired experiments use this helper to replay a reference answer generated
    once from the frozen sample, while preserving the same policy/request
    object for the TE-MSI utility cache and anchor seed.
    """
    task = task_override or row["task"]
    units = units_override or row["information_units"]
    policy = build_policy_from_rule(AllDisclosePolicy(), task, units, candidates)
    materializer = SourceReconstructedCloudBoundaryMaterializer(
        original_prompt=str(row["prompt"]),
        dataset=dataset_override or str(row.get("dataset", "")),
        options=options_override or list((row.get("gold") or {}).get("options") or []),
    )
    artifact, observation = materializer.materialize(task=task, policy=policy)
    request = artifact.request_text
    return policy, observation, request
