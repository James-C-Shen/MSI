#!/usr/bin/env python
"""Run the official PAPILLON delegation module on frozen P0 rows.

This adapter intentionally imports ``PAPILLON/papillon/run_llama_dspy.py`` and
its DSPy-optimized prompt artifact.  It must therefore run in an environment
with PAPILLON's dependencies and against a local OpenAI-compatible Llama or
Mistral server; it does not silently substitute an MSI rule policy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.baseline.external_delegation import delegation_observation, delegation_policy_from_request  # noqa: E402
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility  # noqa: E402
from te_msi.config.env import load_project_env  # noqa: E402
from te_msi.exposure.fast_tie import FastTIEEstimator  # noqa: E402
from te_msi.exposure.versioning import fast_tie_config_from_dict, load_fast_tie_config  # noqa: E402
from te_msi.utility.cache import JSONLCache  # noqa: E402


OPEN_DATASETS = {"wildchat", "sharegpt"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _anchors(path: Path) -> dict[str, str]:
    anchors: dict[str, str] = {}
    for row in _read_jsonl(path):
        if str(row.get("policy_name")) != "all_retain":
            continue
        response = str(row.get("final_response") or row.get("cloud_response") or "")
        if response:
            anchors[str(row["sample_id"])] = response
    return anchors


def _load_official_papillon(args: argparse.Namespace) -> Any:
    papillon_dir = Path(args.papillon_root).resolve() / "papillon"
    if not papillon_dir.is_dir():
        raise FileNotFoundError(f"Missing PAPILLON source directory: {papillon_dir}")
    sys.path.insert(0, str(papillon_dir))
    try:
        import dspy
        from run_llama_dspy import PAPILLON
    except ImportError as exc:
        raise RuntimeError(
            "PAPILLON requires its DSPy environment. Use the PAPILLON environment or install dspy-ai."
        ) from exc
    local_lm = dspy.LM(
        f"openai/{args.local_model}",
        api_base=args.local_base_url,
        api_key=args.local_api_key,
        max_tokens=args.local_max_tokens,
        temperature=0.0,
    )
    dspy.configure(lm=local_lm)
    cloud_lm = dspy.OpenAI(model=args.cloud_model, max_tokens=args.cloud_max_tokens)
    module = PAPILLON(cloud_lm)
    module.load(args.prompt_file, use_legacy_loading=True)
    return module


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="frozen_samples.jsonl")
    parser.add_argument("--all-retain-anchors", required=True, help="policy_results.jsonl containing all_retain")
    parser.add_argument("--output", required=True)
    parser.add_argument("--papillon-root", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--local-model", required=True)
    parser.add_argument("--local-base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--local-api-key", default="EMPTY")
    parser.add_argument("--local-max-tokens", type=int, default=512)
    parser.add_argument("--cloud-model", required=True)
    parser.add_argument("--cloud-max-tokens", type=int, default=128)
    parser.add_argument("--open-utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--utility-cache", required=True)
    parser.add_argument("--embedding-model-path", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.cloud_max_tokens < 1 or args.local_max_tokens < 1:
        raise ValueError("Token limits must be positive")

    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[:args.limit]
    anchors = _anchors(Path(args.all_retain_anchors))
    missing = [str(row["sample_id"]) for row in rows if str(row.get("dataset", "")).lower() in OPEN_DATASETS and str(row["sample_id"]) not in anchors]
    if missing:
        raise ValueError(f"Missing frozen all-retain anchors for {len(missing)} open-task samples")
    api_key = os.getenv(args.api_key_env, "")
    if not api_key:
        raise ValueError(f"{args.api_key_env} is required")
    open_judge = OperationalizeOpenUtilityJudge(
        api_key=api_key,
        model=args.open_utility_model,
        base_url=os.getenv(args.base_url_env) or None,
        cache=JSONLCache(args.utility_cache),
    )
    config = fast_tie_config_from_dict(
        load_fast_tie_config(), embedding_model_path=args.embedding_model_path, enable_semantic_embeddings=True
    )
    fast_tie = FastTIEEstimator(config)
    fast_tie.preload()
    module = _load_official_papillon(args)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if args.resume and output_path.exists():
        completed = {str(row.get("sample_id")) for row in _read_jsonl(output_path) if row.get("status") == "ok"}
    with output_path.open("a" if args.resume else "w", encoding="utf-8") as handle:
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id in completed:
                continue
            started = time.perf_counter()
            try:
                prediction = module(str(row["prompt"]))
                cloud_request = str(getattr(prediction, "prompt", "") or "")
                cloud_response = str(getattr(prediction, "gptResponse", "") or "")
                final_response = str(getattr(prediction, "output", "") or "")
                if not cloud_request or not final_response:
                    raise RuntimeError("Official PAPILLON returned an empty request or final response")
                policy = delegation_policy_from_request(row.get("information_units", []), cloud_request, name="papillon")
                observation = delegation_observation(row.get("task") or {}, cloud_request, policy)
                exposure = fast_tie.estimate(
                    task=row.get("task") or {},
                    information_units=row.get("information_units") or [],
                    allocation_policy=policy,
                    cloud_observation=observation,
                    minimal_cloud_request=cloud_request,
                ).to_dict()
                utility = evaluate_dataset_utility(
                    row,
                    final_response,
                    reference_response=anchors.get(sample_id, ""),
                    open_judge=open_judge if str(row.get("dataset", "")).lower() in OPEN_DATASETS else None,
                )
                result = {
                    "status": "ok",
                    "sample_id": sample_id,
                    "dataset": row.get("dataset"),
                    "policy_name": "papillon",
                    "prompt": row.get("prompt"),
                    "task": row.get("task"),
                    "gold": row.get("gold"),
                    "information_units": row.get("information_units", []),
                    "allocation_policy": policy,
                    "cloud_observation": observation,
                    "minimal_cloud_request": cloud_request,
                    "cloud_response": cloud_response,
                    "final_response": final_response,
                    "reference_response": anchors.get(sample_id) if str(row.get("dataset", "")).lower() in OPEN_DATASETS else None,
                    "fast_tie": exposure,
                    "utility": utility,
                    "system": {
                        "cloud_calls": 1,
                        "local_calls": 2,
                        "elapsed_seconds": time.perf_counter() - started,
                        "cloud_request_characters": len(cloud_request),
                    },
                    "metadata": {
                        "implementation": "official_papillon_dspy_adapter_v1",
                        "papillon_root": str(Path(args.papillon_root).resolve()),
                        "prompt_file": str(Path(args.prompt_file).resolve()),
                        "local_model": args.local_model,
                        "cloud_model": args.cloud_model,
                    },
                }
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
            except Exception as exc:
                if args.strict:
                    raise
                handle.write(json.dumps({"status": "error", "sample_id": sample_id, "dataset": row.get("dataset"), "error": str(exc)}, ensure_ascii=False) + "\n")
                handle.flush()


if __name__ == "__main__":
    main()
