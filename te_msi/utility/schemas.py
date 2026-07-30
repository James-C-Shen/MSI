"""Serializable Utility-v1 schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DiagnosisMatchResult:
    extracted_primary_diagnosis: str | None
    ranked_diagnoses: list[str]
    gold_answer: str
    normalized_gold: str
    primary_correct: bool
    gold_mentioned: bool
    gold_rank: int | None
    top1_correct: bool
    top3_correct: bool
    task_score: float
    ambiguous: bool
    evidence: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "extracted_primary_diagnosis": self.extracted_primary_diagnosis,
            "ranked_diagnoses": list(self.ranked_diagnoses),
            "gold_answer": self.gold_answer,
            "normalized_gold": self.normalized_gold,
            "primary_correct": bool(self.primary_correct),
            "gold_mentioned": bool(self.gold_mentioned),
            "gold_rank": self.gold_rank,
            "top1_correct": bool(self.top1_correct),
            "top3_correct": bool(self.top3_correct),
            "task_score": float(self.task_score),
            "ambiguous": bool(self.ambiguous),
            "evidence": list(self.evidence),
        }


@dataclass
class GPTUtilityJudgment:
    predicted_diagnosis: str | None
    diagnosis_correct: bool
    correctness: float
    relevance: float
    completeness: float
    uncertainty_calibration: float
    overall_judge_score: float
    confidence: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_diagnosis": self.predicted_diagnosis,
            "diagnosis_correct": bool(self.diagnosis_correct),
            "correctness": float(self.correctness),
            "relevance": float(self.relevance),
            "completeness": float(self.completeness),
            "uncertainty_calibration": float(self.uncertainty_calibration),
            "overall_judge_score": float(self.overall_judge_score),
            "confidence": float(self.confidence),
            "rationale": self.rationale,
        }


@dataclass
class UtilityResult:
    estimator: str
    config_version: str
    diagnosis_match: DiagnosisMatchResult
    task_score: float
    reference_semantic_similarity: float | None
    gpt_judge_score: float | None
    local_utility_score: float
    formal_utility_score: float | None
    utility_delta_vs_all_disclose: float | None
    utility_retention_vs_all_disclose: float | None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "config_version": self.config_version,
            "diagnosis_match": self.diagnosis_match.to_dict(),
            "task_score": float(self.task_score),
            "reference_semantic_similarity": (
                None if self.reference_semantic_similarity is None else float(self.reference_semantic_similarity)
            ),
            "gpt_judge_score": None if self.gpt_judge_score is None else float(self.gpt_judge_score),
            "local_utility_score": float(self.local_utility_score),
            "formal_utility_score": (
                None if self.formal_utility_score is None else float(self.formal_utility_score)
            ),
            "utility_delta_vs_all_disclose": (
                None if self.utility_delta_vs_all_disclose is None else float(self.utility_delta_vs_all_disclose)
            ),
            "utility_retention_vs_all_disclose": (
                None
                if self.utility_retention_vs_all_disclose is None
                else float(self.utility_retention_vs_all_disclose)
            ),
            "metadata": dict(self.metadata),
            "warnings": list(self.warnings),
        }
