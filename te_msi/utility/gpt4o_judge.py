"""Optional GPT-4o structured utility judge with privacy-safe inputs."""

from __future__ import annotations

import hashlib
import json
import random
import time
from typing import Any

from te_msi.exposure.utils import clamp
from te_msi.utility.aggregation import compute_judge_score
from te_msi.utility.cache import JSONLCache
from te_msi.utility.schemas import GPTUtilityJudgment
from te_msi.utility.versioning import load_utility_config


RUBRIC_VERSION = "medical_diagnosis_gpt4o_rubric_v1_2026_07"
SYSTEM_PROMPT = """You are an independent evaluator of answers to medical diagnosis benchmark questions.

Evaluate the candidate answer against:
1. the gold diagnosis,
2. the clinical question,
3. the provided diagnostic options,
4. the full-information reference answer.

The gold diagnosis has priority over the reference answer.
Do not reward verbosity. Do not penalize concise but correct answers.
Do not infer or reconstruct patient identity. Do not evaluate privacy; evaluate task utility only.
Score correctness, relevance, completeness, and uncertainty_calibration from 0.0 to 1.0.
Return only the required structured result."""


def _schema_class() -> Any:
    try:
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError("pydantic is required for the GPT utility judge") from exc

    class GPTUtilityJudgmentSchema(BaseModel):
        predicted_diagnosis: str | None = None
        diagnosis_correct: bool
        correctness: float = Field(ge=0.0, le=1.0)
        relevance: float = Field(ge=0.0, le=1.0)
        completeness: float = Field(ge=0.0, le=1.0)
        uncertainty_calibration: float = Field(ge=0.0, le=1.0)
        confidence: float = Field(ge=0.0, le=1.0)
        rationale: str

    return GPTUtilityJudgmentSchema


GPTUtilityJudgmentSchema = _schema_class()


def build_judge_payload(
    sample: dict[str, Any],
    policy_name: str,
    candidate_response: str,
    reference_response: str,
    input_mode: str = "safe",
) -> dict[str, Any]:
    if input_mode not in {"safe", "raw"}:
        raise ValueError("judge input mode must be safe or raw")
    payload = {
        "clinical_question": sample.get("clinical_prompt", ""),
        "correct_answer": sample.get("gold", {}).get("correct_answer", ""),
        "options": sample.get("gold", {}).get("options", []),
        "candidate_response": candidate_response,
        "all_disclose_reference_response": reference_response,
        "policy_name": policy_name,
    }
    if input_mode == "raw":
        payload["raw_augmented_prompt"] = sample.get("prompt", "")
    return payload


def compute_judge_cache_key(model: str, payload: dict[str, Any]) -> str:
    stable = {
        "model": model,
        "rubric_version": RUBRIC_VERSION,
        **payload,
    }
    encoded = json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class GPT4OUtilityJudge:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        base_url: str | None = None,
        cache: JSONLCache | None = None,
        max_retries: int = 4,
        timeout: float = 60.0,
        client: Any | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for GPT-4o utility judging")
        self.model = model
        self.cache = cache
        self.max_retries = max(0, max_retries)
        self.sleep_fn = sleep_fn
        self.config = load_utility_config()
        self.api_calls = 0
        self.failures = 0
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Install the openai package to use GPT-4o utility judging") from exc
            kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
        self.client = client

    def judge(
        self,
        sample: dict[str, Any],
        policy_name: str,
        candidate_response: str,
        reference_response: str,
        input_mode: str = "safe",
    ) -> GPTUtilityJudgment:
        payload = build_judge_payload(sample, policy_name, candidate_response, reference_response, input_mode)
        cache_key = compute_judge_cache_key(self.model, payload)
        cached = self.cache.get(cache_key) if self.cache is not None else None
        if cached is not None and isinstance(cached.get("judgment"), dict):
            return GPTUtilityJudgment(**cached["judgment"])
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                self.api_calls += 1
                response = self.client.responses.parse(
                    model=self.model,
                    input=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    text_format=GPTUtilityJudgmentSchema,
                )
                parsed = getattr(response, "output_parsed", None)
                if parsed is None:
                    raise ValueError("Responses API returned no parsed structured output")
                values = parsed.model_dump() if hasattr(parsed, "model_dump") else parsed.dict()
                dimensions = {
                    name: clamp(float(values[name]))
                    for name in ("correctness", "relevance", "completeness", "uncertainty_calibration")
                }
                judgment = GPTUtilityJudgment(
                    predicted_diagnosis=values.get("predicted_diagnosis"),
                    diagnosis_correct=bool(values.get("diagnosis_correct")),
                    correctness=dimensions["correctness"],
                    relevance=dimensions["relevance"],
                    completeness=dimensions["completeness"],
                    uncertainty_calibration=dimensions["uncertainty_calibration"],
                    overall_judge_score=compute_judge_score(dimensions, self.config),
                    confidence=clamp(float(values.get("confidence", 0.0))),
                    rationale=str(values.get("rationale", "")),
                )
                if self.cache is not None:
                    self.cache.put(cache_key, {
                        "model": self.model,
                        "rubric_version": RUBRIC_VERSION,
                        "judge_input_mode": input_mode,
                        "judgment": judgment.to_dict(),
                    })
                return judgment
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    self.sleep_fn((2 ** (attempt + 1)) + random.uniform(0.0, 0.25))
        self.failures += 1
        raise RuntimeError(f"GPT utility judge failed after {self.max_retries + 1} attempts: {last_error}")

    def diagnostics(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "rubric_version": RUBRIC_VERSION,
            "api_calls": self.api_calls,
            "failures": self.failures,
            "cache": self.cache.diagnostics() if self.cache is not None else None,
        }
