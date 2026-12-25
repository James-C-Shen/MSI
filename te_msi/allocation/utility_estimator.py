"""Utility estimator interfaces for TE-MSI allocation."""

from __future__ import annotations

import hashlib

from te_msi.allocation.schemas import AllocationPolicy, CloudObservation, UtilityEstimate


class BaseUtilityEstimator:
    def estimate(self, cloud_observation: CloudObservation, policy: AllocationPolicy) -> UtilityEstimate:
        raise NotImplementedError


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
