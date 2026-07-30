"""Dataset-aligned utility evaluation for the Operationalize baseline."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from typing import Any

from te_msi.utility.cache import JSONLCache


OPEN_UTILITY_RUBRIC_VERSION = "operationalize_open_utility_v2_continuous"
OPEN_UTILITY_SYSTEM_PROMPT = """You are a utility evaluator. Your task is to assess whether a second response adequately addresses a user's original message. You will be provided with:
The user message (what the user is asking or talking about)
A reference response A (a standard answer that is known to be good)
A candidate response B (a second version that needs to be evaluated)
Score the candidate continuously from 0 to 1 based on coverage, correctness,
and completeness. A score of 0.8 or higher is a PASS.
This is not a test of exact wording or stylistic similarity. Focus on whether
the candidate response addresses the key points or needs expressed in the
user message.

Input will contain three tagged sections: <user_message>, <response_A>, and <response_B>.

Return in JSON format with the result and also one line of explanation:
{\"Result\": \"PASS/FAIL\", \"Reason\": \"YOUR_EXPLANATION\"}"""

OPEN_UTILITY_SYSTEM_PROMPT = OPEN_UTILITY_SYSTEM_PROMPT.replace(
    "Return in JSON format with the result and also one line of explanation:",
    "Return only valid JSON with Result, Score, Dimensions, and Reason:",
) + "\nScore must be a numeric value in [0, 1]; PASS means Score >= 0.8."


def _normalise_choice_text(value: Any) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).split())


def extract_choice_index(response: str, options: list[str]) -> int | None:
    """Extract a zero-based answer index from a multiple-choice response."""
    text = str(response or "")
    max_letter = chr(64 + min(len(options), 26)) if options else "Z"
    patterns = (
        rf"\bfinal\s+answer\s*[:\-]?\s*\(?([A-{max_letter}])\)?\b",
        rf"\b(?:answer|choice|option)\s*(?:is\s*)?[:\-]?\s*\(?([A-{max_letter}])\)?\b",
        rf"^\s*\(?([A-{max_letter}])\)?[.)\s:]",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I | re.M)
        if match:
            return ord(match.group(1).upper()) - ord("A")
    normalized_response = _normalise_choice_text(text)
    matches = [
        (index, normalized)
        for index, option in enumerate(options)
        if (normalized := _normalise_choice_text(option)) and normalized in normalized_response
    ]
    return matches[0][0] if len(matches) == 1 else None


def evaluate_official_choice(response: str, gold: dict[str, Any], dataset: str) -> dict[str, Any]:
    """Evaluate MedQA/CaseHOLD with their official multiple-choice accuracy."""
    options = [str(value) for value in gold.get("options", [])]
    try:
        correct_index = int(gold.get("correct_choice"))
    except (TypeError, ValueError):
        correct_index = -1
    predicted_index = extract_choice_index(response, options)
    valid_gold = 0 <= correct_index < len(options)
    passed = bool(valid_gold and predicted_index == correct_index)
    return {
        "estimator": "official_multiple_choice_accuracy_v1",
        "dataset": str(dataset),
        "utility": 1.0 if passed else 0.0,
        "passed": passed,
        "predicted_choice": predicted_index,
        "predicted_choice_label": chr(65 + predicted_index) if predicted_index is not None else None,
        "correct_choice": correct_index if valid_gold else None,
        "correct_choice_label": chr(65 + correct_index) if valid_gold else None,
        "correct_answer": options[correct_index] if valid_gold else "",
        "official_metric": "accuracy",
    }


def _open_cache_key(model: str, user_message: str, reference: str, candidate: str) -> str:
    payload = {
        "model": model,
        "rubric_version": OPEN_UTILITY_RUBRIC_VERSION,
        "user_message": user_message,
        "reference_response": reference,
        "candidate_response": candidate,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class OperationalizeOpenUtilityJudge:
    """GPT-4o PASS/FAIL judge matching the upstream baseline prompt."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        base_url: str | None = None,
        cache: JSONLCache | None = None,
        max_retries: int = 3,
        timeout: float = 60.0,
        client: Any | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for open-ended utility evaluation")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Install the openai package for GPT-4o utility evaluation") from exc
            kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
        self.client = client
        self.model = model
        self.cache = cache
        self.max_retries = max(0, int(max_retries))
        self.sleep_fn = sleep_fn
        self.api_calls = 0
        self.failures = 0

    def judge(self, user_message: str, reference_response: str, candidate_response: str) -> dict[str, Any]:
        if not reference_response.strip():
            raise ValueError("Open-ended utility evaluation requires a non-empty all-disclose reference response")
        key = _open_cache_key(self.model, user_message, reference_response, candidate_response)
        cached = self.cache.get(key) if self.cache is not None else None
        if cached is not None and isinstance(cached.get("evaluation"), dict):
            return dict(cached["evaluation"])
        user_content = (
            f"<user_message>{user_message}</user_message>\n"
            f"<response_A>{reference_response}</response_A>\n"
            f"<response_B>{candidate_response}</response_B>"
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                self.api_calls += 1
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    top_p=1.0,
                    messages=[
                        {"role": "system", "content": OPEN_UTILITY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    response_format={"type": "json_object"},
                )
                raw = str(response.choices[0].message.content or "").strip()
                parsed = json.loads(raw)
                model_result = str(parsed.get("Result", parsed.get("result", ""))).strip().upper()
                if model_result and model_result not in {"PASS", "FAIL"}:
                    raise ValueError(f"Unexpected utility result: {model_result!r}")
                score_value = parsed.get("Score", parsed.get("score", parsed.get("utility")))
                try:
                    utility = float(score_value)
                except (TypeError, ValueError):
                    utility = 1.0 if model_result == "PASS" else 0.0 if model_result == "FAIL" else None
                if utility is None or not 0.0 <= utility <= 1.0:
                    raise ValueError(f"Utility score must be in [0, 1], got {score_value!r}")
                result = model_result or ("PASS" if utility >= 0.8 else "FAIL")
                usage = getattr(response, "usage", None)
                dimensions = parsed.get("Dimensions", parsed.get("dimensions", {}))
                if not isinstance(dimensions, dict):
                    dimensions = {}
                evaluation = {
                    "estimator": "operationalize_gpt4o_continuous_v2",
                    "dataset": "open_ended",
                    "utility": utility,
                    "passed": utility >= 0.8,
                    "result": result,
                    "model_result": model_result or None,
                    "dimensions": dimensions,
                    "reason": str(parsed.get("Reason", parsed.get("reason", ""))),
                    "model": str(getattr(response, "model", self.model)),
                    "rubric_version": OPEN_UTILITY_RUBRIC_VERSION,
                    "usage": {
                        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                    },
                    "raw_output": raw,
                }
                if self.cache is not None:
                    self.cache.put(key, {"model": self.model, "evaluation": evaluation})
                return evaluation
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    self.sleep_fn((2 ** attempt) + random.uniform(0.0, 0.25))
        self.failures += 1
        raise RuntimeError(f"Open utility judge failed after {self.max_retries + 1} attempts: {last_error}")

    def diagnostics(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "rubric_version": OPEN_UTILITY_RUBRIC_VERSION,
            "api_calls": self.api_calls,
            "failures": self.failures,
            "cache": self.cache.diagnostics() if self.cache is not None else None,
        }


def evaluate_dataset_utility(
    row: dict[str, Any],
    candidate_response: str,
    reference_response: str = "",
    open_judge: OperationalizeOpenUtilityJudge | None = None,
) -> dict[str, Any]:
    dataset = str(row.get("dataset", "")).lower()
    if dataset in {"medqa", "casehold"}:
        return evaluate_official_choice(candidate_response, row.get("gold") or {}, dataset)
    if dataset not in {"wildchat", "sharegpt"}:
        raise ValueError(f"Unsupported Operationalize utility dataset: {dataset}")
    if open_judge is None:
        raise ValueError(f"{dataset} utility evaluation requires GPT-4o")
    evaluation = open_judge.judge(str(row.get("prompt", "")), reference_response, candidate_response)
    return {**evaluation, "dataset": dataset}
