#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.utility.gpt4o_judge import GPT4OUtilityJudge, GPTUtilityJudgmentSchema
from te_msi.config.env import load_project_env


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Check optional OpenAI utility judge")
    parser.add_argument("--model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--json-out")
    args = parser.parse_args()
    key = os.getenv(args.api_key_env, "")
    status = {"model": args.model, "api_key_present": bool(key), "live": args.live}
    try:
        from openai import OpenAI
        status["openai_importable"] = True
        client = OpenAI(api_key=key or "not-a-real-key", max_retries=0)
        status["responses_api_present"] = hasattr(client, "responses")
    except Exception as exc:
        status.update({"openai_importable": False, "error": type(exc).__name__})
    try:
        GPTUtilityJudgmentSchema(
            diagnosis_correct=True, correctness=1, relevance=1, completeness=1,
            uncertainty_calibration=1, confidence=1, rationale="schema check",
        )
        status["schema_valid"] = True
    except Exception:
        status["schema_valid"] = False
    if args.live:
        if not key:
            raise SystemExit(f"{args.api_key_env} is required for --live")
        judge = GPT4OUtilityJudge(key, args.model, os.getenv(args.base_url_env) or None)
        sample = {
            "clinical_prompt": "A patient presents with cough and fever. What is the likely diagnosis?",
            "gold": {"correct_answer": "Pneumonia", "options": ["Pneumonia", "Migraine"]},
        }
        status["judgment"] = judge.judge(
            sample, "all_retain", "The likely diagnosis is pneumonia.",
            "The likely diagnosis is pneumonia.",
        ).to_dict()
        status["diagnostics"] = judge.diagnostics()
    rendered = json.dumps(status, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_out:
        Path(args.json_out).write_text(rendered, encoding="utf-8")
    if not status.get("openai_importable") or not status.get("schema_valid"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
