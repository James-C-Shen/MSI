"""Utility estimator interfaces for TE-MSI allocation."""

from __future__ import annotations

import hashlib

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, UtilityEstimate


class BaseUtilityEstimator:
    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        raise NotImplementedError


class DependencyCoverageUtilityEstimator(BaseUtilityEstimator):
    """Deterministic utility metric over dependency-weighted visible content."""

    QUALITY = {"local": 0.0, "obfuscate": 0.65, "abstract": 0.8, "disclose": 1.0}

    def __init__(self, *, surrogate: bool = False) -> None:
        self.surrogate = bool(surrogate)

    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        exposure_details = policy.exposure.details if policy.exposure is not None else {}
        request = str(exposure_details.get("minimal_cloud_request") or "")
        boundary = exposure_details.get("request_emission_consistency")
        if not request or not isinstance(boundary, dict) or not boundary.get("valid"):
            raise ValueError("Utility requires a validated final cloud request from Fast-TIE")
        if cloud_observation.request_text != request:
            raise ValueError("Utility and Fast-TIE must use the same CloudRequestArtifact")
        if cloud_observation.request_hash != hashlib.sha256(request.encode("utf-8")).hexdigest():
            raise ValueError("Utility received a mismatched cloud request hash")
        weights = [max(0.0, float(unit.task_dependency)) for unit in policy.allocated_units]
        if not any(weights):
            weights = [1.0 for _ in policy.allocated_units]
        denominator = sum(weights)
        numerator = 0.0
        for unit, weight in zip(policy.allocated_units, weights):
            action = unit.action.value
            quality = self.QUALITY.get(action, 0.0)
            if action != "local" and (not unit.visible_to_cloud or not str(unit.transformed_content or "").strip()):
                quality = 0.0
            numerator += weight * quality
        utility = numerator / denominator if denominator else 0.0
        return UtilityEstimate(
            utility=max(0.0, min(1.0, utility)),
            details={
                "estimator": (
                    "offline_dependency_coverage_surrogate_v1"
                    if self.surrogate else "dependency_coverage_utility_v1"
                ),
                "is_surrogate": self.surrogate,
                "is_end_task_utility": False,
                "utility_evidence_type": "dry_run" if self.surrogate else "dependency_surrogate",
                "minimal_cloud_request": request,
                "request_sha256": hashlib.sha256(request.encode("utf-8")).hexdigest(),
                "boundary_validated": True,
            },
        )


class OfflineUtilitySurrogate(DependencyCoverageUtilityEstimator):
    def __init__(self) -> None:
        super().__init__(surrogate=True)

class EndTaskUtility(BaseUtilityEstimator):
    """Evaluate the exact cloud request scored by TIE, then refine locally."""

    def __init__(self, cloud, local, task, units, row, judge):
        self.cloud = cloud
        self.local = local
        self.task = task
        self.units = units
        self.row = row
        self.judge = judge
        self.cloud_calls = 0

    def estimate(self, cloud_observation, policy):
        from te_msi.pipeline.result_fusion import fuse_with_local_model
        from te_msi.utility.scoring import evaluate_dataset_utility

        request = cloud_observation.request_text
        details = policy.exposure.details
        if (not request or request != details.get("minimal_cloud_request")
                or not details.get("request_emission_consistency", {}).get("valid")
                or hashlib.sha256(request.encode()).hexdigest() != cloud_observation.request_hash):
            raise ValueError("Unvalidated cloud request")
        response = self.cloud.generate(request)
        self.cloud_calls += 1
        answer = fuse_with_local_model(
            local_model_client=self.local, original_prompt=self.row["prompt"],
            task=self.task, information_units=self.units, allocation_policy=policy,
            cloud_response=response, dataset=self.row["dataset"],
            options=self.row.get("gold", {}).get("options", []),
        )
        score = evaluate_dataset_utility(
            self.row, answer, self.row.get("reference_response", ""), self.judge
        )
        return UtilityEstimate(utility=float(score["utility"]), details={
            "estimator": "end_task", "is_end_task_utility": True,
            "utility_evidence_type": "official_end_task_metric" if self.judge is None
                                     else "reference_based_llm_judge",
            "minimal_cloud_request": request, "evaluation": score,
            "cloud_response": response, "final_response": answer,
        })
