"""Runtime adapters for real Fast-TIE and cloud utility action search."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.policy_library import AllRetainPolicy, build_policy_from_rule
from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, ExposureEstimate, UtilityEstimate
from te_msi.allocation.utility_estimator import BaseUtilityEstimator
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.pipeline.action_comparison import build_source_reconstructed_cloud_request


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
    ) -> None:
        self.estimator = estimator
        self.task = task
        self.information_units = information_units
        self.original_prompt = original_prompt
        self.instruction = instruction
        self.calls = 0

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> ExposureEstimate:
        request = build_source_reconstructed_cloud_request(
            self.original_prompt,
            self.task,
            policy.allocated_units,
            self.instruction,
        )
        result = self.estimator.estimate(
            task=self.task,
            information_units=self.information_units,
            allocation_policy=policy,
            cloud_observation=cloud_observation,
            minimal_cloud_request=request,
        )
        self.calls += 1
        return ExposureEstimate(
            total_exposure=float(result.total_exposure),
            details={
                "fast_tie": result.to_dict(),
                "minimal_cloud_request": request,
            },
        )


class CloudSearchUtilityEstimator(BaseUtilityEstimator):
    """Generate one cloud answer and evaluate dataset utility for each state."""

    def __init__(
        self,
        row: dict[str, Any],
        cloud_client: Any,
        reference_response: str = "",
        open_judge: OperationalizeOpenUtilityJudge | None = None,
    ) -> None:
        self.row = row
        self.cloud_client = cloud_client
        self.reference_response = reference_response
        self.open_judge = open_judge
        self.cache: dict[str, UtilityEstimate] = {}
        self.response_cache: dict[str, tuple[str, str]] = {}
        self.cloud_calls = 0
        self.cache_hits = 0

    def seed_response(self, policy: AllocationPolicy, response: str, request: str) -> None:
        self.response_cache[policy_state_key(policy)] = (response, request)

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        key = policy_state_key(policy)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        exposure_details = policy.exposure.details if policy.exposure is not None else {}
        request = str(exposure_details.get("minimal_cloud_request", ""))
        if not request:
            raise ValueError("Fast-TIE exposure evaluation must run before cloud utility evaluation")
        seeded = self.response_cache.get(key)
        if seeded is not None:
            response, seeded_request = seeded
            request = seeded_request or request
        else:
            response = self.cloud_client.generate(request)
            self.cloud_calls += 1
        evaluation = evaluate_dataset_utility(
            self.row,
            response,
            reference_response=self.reference_response,
            open_judge=self.open_judge,
        )
        estimate = UtilityEstimate(
            utility=float(evaluation["utility"]),
            details={
                "evaluation": evaluation,
                "cloud_response": response,
                "minimal_cloud_request": request,
                "state_key": key,
            },
        )
        self.cache[key] = estimate
        return estimate

    def diagnostics(self) -> dict[str, Any]:
        return {
            "cloud_calls": self.cloud_calls,
            "cache_hits": self.cache_hits,
            "cache_entries": len(self.cache),
            "seeded_responses": len(self.response_cache),
        }


def build_all_retain_reference(
    row: dict[str, Any],
    candidates: dict[str, list[Any]],
    cloud_client: Any,
) -> tuple[str, AllocationPolicy, CloudObservation, str]:
    task = row["task"]
    units = row["information_units"]
    policy = build_policy_from_rule(AllRetainPolicy(), task, units, candidates)
    observation = CloudObservationBuilder().build(task, policy.allocated_units)
    request = build_source_reconstructed_cloud_request(
        str(row["prompt"]),
        task,
        policy.allocated_units,
        str(row["instruction"]),
    )
    response = cloud_client.generate(request)
    return response, policy, observation, request
