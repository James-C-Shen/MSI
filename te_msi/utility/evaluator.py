"""Utility-v1 evaluation across policy responses for one diagnosis sample."""

from __future__ import annotations

from typing import Any

from te_msi.utility.aggregation import compute_formal_utility, compute_local_utility
from te_msi.utility.diagnosis_matching import extract_ranked_diagnoses
from te_msi.utility.reference_similarity import ReferenceSimilarityEvaluator
from te_msi.utility.schemas import GPTUtilityJudgment, UtilityResult
from te_msi.utility.versioning import frozen_utility_metadata, load_utility_config


class MedicalDiagnosisUtilityEvaluator:
    def __init__(self, similarity_evaluator: ReferenceSimilarityEvaluator | None = None) -> None:
        self.config = load_utility_config()
        self.config_metadata = frozen_utility_metadata(self.config)
        self.similarity_evaluator = similarity_evaluator

    def evaluate_responses(
        self,
        sample: dict[str, Any],
        policy_responses: dict[str, str],
        judgments: dict[str, GPTUtilityJudgment] | None = None,
        compute_reference_similarity: bool = True,
    ) -> dict[str, UtilityResult]:
        gold = sample.get("gold", {})
        gold_answer = str(gold.get("correct_answer", ""))
        options = [str(value) for value in gold.get("options", [])]
        reference = str(policy_responses.get("all_disclose", ""))
        preliminary: dict[str, UtilityResult] = {}
        for policy_name, response in policy_responses.items():
            match = extract_ranked_diagnoses(response, options, gold_answer)
            warnings: list[str] = []
            if compute_reference_similarity and self.similarity_evaluator is not None:
                similarity = self.similarity_evaluator.similarity(
                    response,
                    reference,
                    is_reference=policy_name == "all_disclose",
                )
                if self.similarity_evaluator.backend is None:
                    warnings.append("reference_similarity_backend_unavailable")
            elif compute_reference_similarity:
                similarity = 1.0 if policy_name == "all_disclose" and reference else 0.0
                warnings.append("reference_similarity_backend_unavailable")
            else:
                similarity = None
            local_similarity = 0.0 if similarity is None else similarity
            local_score = (
                compute_local_utility(match.task_score, local_similarity, self.config)
                if compute_reference_similarity
                else match.task_score
            )
            judgment = (judgments or {}).get(policy_name)
            judge_score = judgment.overall_judge_score if judgment is not None else None
            formal = compute_formal_utility(match.task_score, local_similarity, judge_score, self.config)
            if judgments is not None and judgment is None:
                warnings.append("gpt_judge_unavailable")
            preliminary[policy_name] = UtilityResult(
                estimator="medical_diagnosis_utility_v1",
                config_version=str(self.config["config_version"]),
                diagnosis_match=match,
                task_score=match.task_score,
                reference_semantic_similarity=similarity,
                gpt_judge_score=judge_score,
                local_utility_score=local_score,
                formal_utility_score=formal,
                utility_delta_vs_all_disclose=None,
                utility_retention_vs_all_disclose=None,
                metadata={
                    **self.config_metadata,
                    "policy_name": policy_name,
                    "reference_policy": "all_disclose",
                    "reference_similarity_is_not_accuracy": True,
                    "gpt_judgment": judgment.to_dict() if judgment is not None else None,
                },
                warnings=warnings,
            )

        reference_result = preliminary.get("all_disclose")
        for result in preliminary.values():
            if reference_result is None:
                result.warnings.append("all_disclose_reference_missing")
                continue
            use_formal = result.formal_utility_score is not None and reference_result.formal_utility_score is not None
            value = result.formal_utility_score if use_formal else result.local_utility_score
            reference_value = (
                reference_result.formal_utility_score if use_formal else reference_result.local_utility_score
            )
            result.utility_delta_vs_all_disclose = float(value - reference_value)
            result.utility_retention_vs_all_disclose = (
                float(value / reference_value) if reference_value is not None and reference_value > 1e-8 else None
            )
            result.metadata["comparison_utility_field"] = (
                "formal_utility_score" if use_formal else "local_utility_score"
            )
        return preliminary
