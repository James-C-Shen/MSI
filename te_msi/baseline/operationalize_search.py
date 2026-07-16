"""Runtime adapters for real Fast-TIE and cloud utility action search."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.actions import InformationAction
from te_msi.allocation.policy_library import AllRetainPolicy, build_policy_from_rule
from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, ExposureEstimate, UtilityEstimate
from te_msi.allocation.utility_estimator import BaseUtilityEstimator
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.pipeline.action_comparison import build_source_reconstructed_cloud_request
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
        self.calls = 0
        self.cache: dict[str, ExposureEstimate] = {}
        self.cache_hits = 0

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> ExposureEstimate:
        state_key = policy_state_key(policy)
        cached = self.cache.get(state_key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        request = build_source_reconstructed_cloud_request(
            self.original_prompt,
            self.task,
            policy.allocated_units,
            self.instruction,
            dataset=self.dataset,
            options=self.options,
        )
        result = self.estimator.estimate(
            task=self.task,
            information_units=self.information_units,
            allocation_policy=policy,
            cloud_observation=cloud_observation,
            minimal_cloud_request=request,
        )
        self.calls += 1
        estimate = ExposureEstimate(
            total_exposure=float(result.total_exposure),
            details={
                "fast_tie": result.to_dict(),
                "minimal_cloud_request": request,
            },
        )
        self.cache[state_key] = estimate
        return estimate

    def diagnostics(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "cache_entries": len(self.cache),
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
        persistent_utility_cache: JSONLCache | None = None,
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
        self.request_response_cache: dict[str, str] = {}
        self.persistent_utility_cache = persistent_utility_cache
        self.failure_aware_repair = bool(failure_aware_repair)
        self.repair_utility_threshold = float(repair_utility_threshold)
        self.phase2_refine_min_redact_rate = float(phase2_refine_min_redact_rate)
        self.max_phase2_refiner_calls_per_item = int(max_phase2_refiner_calls_per_item)
        self.cloud_calls = 0
        self.cache_hits = 0
        self.persistent_cache_hits = 0
        self.response_cache_hits = 0
        self.request_response_cache_hits = 0
        self.failure_aware_refiner_calls = 0
        self.failure_aware_repair_successes = 0
        self.failure_aware_skipped_baseline_pass = 0
        self.failure_aware_skipped_low_redact = 0
        self.failure_aware_skipped_budget = 0

    @staticmethod
    def _request_key(request: str) -> str:
        return hashlib.sha256(request.encode("utf-8")).hexdigest()

    def _utility_cache_key(self, state_key: str, request: str) -> str:
        payload = {
            "sample_id": self.row.get("sample_id"),
            "dataset": self.dataset,
            "prompt": self.row.get("prompt", ""),
            "state_key": state_key,
            "request": request,
            "reference_response": self.reference_response,
            "cloud_model": getattr(self.cloud_client, "model", None),
            "cloud_base_url": getattr(self.cloud_client, "base_url", None),
            "local_model": getattr(self.local_client, "model_path", None),
            "local_max_new_tokens": getattr(self.local_client, "max_new_tokens", None),
            "failure_aware_repair": self.failure_aware_repair,
            "repair_utility_threshold": self.repair_utility_threshold,
            "phase2_refine_min_redact_rate": self.phase2_refine_min_redact_rate,
            "max_phase2_refiner_calls_per_item": self.max_phase2_refiner_calls_per_item,
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _redact_equivalent_rate(policy: AllocationPolicy) -> tuple[float, int, int]:
        """Return protected-item rate using the complete sensitive-unit denominator.

        MSI maps baseline REDACT to ``obfuscate``. ``local`` is counted too:
        it is strictly more private because that IU is not sent to the cloud.
        The denominator is every IU explicitly marked as a baseline entity; if
        a parsed dataset has no such annotation, all allocated IUs are used.
        """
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
        key = policy_state_key(policy)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        exposure_details = policy.exposure.details if policy.exposure is not None else {}
        request = str(exposure_details.get("minimal_cloud_request", ""))
        if not request:
            raise ValueError("Fast-TIE exposure evaluation must run before cloud utility evaluation")
        persistent_key = self._utility_cache_key(key, request)
        # Failure-aware refinement has an order-dependent per-item call
        # budget. A persisted *final* estimate would bypass that budget on a
        # replay, so only use the complete-estimate cache for legacy mode.
        if self.persistent_utility_cache is not None and not self.failure_aware_repair:
            cached_payload = self.persistent_utility_cache.get(persistent_key)
            cached_estimate = cached_payload.get("utility_estimate") if cached_payload else None
            if isinstance(cached_estimate, dict):
                estimate = UtilityEstimate(
                    utility=float(cached_estimate.get("utility", 0.0)),
                    details=dict(cached_estimate.get("details") or {}),
                )
                self.cache[key] = estimate
                self.cache_hits += 1
                self.persistent_cache_hits += 1
                return estimate
        seeded = self.response_cache.get(key)
        if seeded is not None:
            self.response_cache_hits += 1
            response, seeded_request = seeded
            request = seeded_request or request
        else:
            request_key = self._request_key(request)
            response = self.request_response_cache.get(request_key)
            if response is not None:
                self.request_response_cache_hits += 1
            else:
                response = self.cloud_client.generate(request)
                self.cloud_calls += 1
                self.request_response_cache[request_key] = response
        baseline_evaluation = evaluate_dataset_utility(
            self.row,
            response,
            reference_response=self.reference_response,
            open_judge=self.open_judge,
        )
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
            evaluation = evaluate_dataset_utility(
                self.row,
                final_response,
                reference_response=self.reference_response,
                open_judge=self.open_judge,
            )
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
                evaluation = evaluate_dataset_utility(
                    self.row,
                    final_response,
                    reference_response=self.reference_response,
                    open_judge=self.open_judge,
                )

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
        if self.persistent_utility_cache is not None and not self.failure_aware_repair:
            self.persistent_utility_cache.put(
                persistent_key,
                {
                    "state_key": key,
                    "utility_estimate": estimate.to_dict(),
                },
            )
        return estimate

    def diagnostics(self) -> dict[str, Any]:
        return {
            "cloud_calls": self.cloud_calls,
            "local_refine_calls": self.local_client.generate_count if self.local_client is not None else 0,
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
            "request_response_cache_entries": len(self.request_response_cache),
            "persistent_utility_cache": (
                self.persistent_utility_cache.diagnostics()
                if self.persistent_utility_cache is not None
                else None
            ),
        }


def build_all_retain_reference(
    row: dict[str, Any],
    candidates: dict[str, list[Any]],
    cloud_client: Any,
    task_override: dict[str, Any] | None = None,
    units_override: list[dict[str, Any]] | None = None,
    dataset_override: str | None = None,
    options_override: list[Any] | None = None,
) -> tuple[str, AllocationPolicy, CloudObservation, str]:
    task = task_override or row["task"]
    units = units_override or row["information_units"]
    policy = build_policy_from_rule(AllRetainPolicy(), task, units, candidates)
    observation = CloudObservationBuilder().build(task, policy.allocated_units)
    request = build_source_reconstructed_cloud_request(
        str(row["prompt"]),
        task,
        policy.allocated_units,
        str(row["instruction"]),
        dataset=dataset_override or str(row.get("dataset", "")),
        options=options_override or list((row.get("gold") or {}).get("options") or []),
    )
    response = cloud_client.generate(request)
    return response, policy, observation, request
