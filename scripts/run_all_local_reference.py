#!/usr/bin/env python
"""Run the all-local capability reference on frozen Operationalize-DM rows."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.baseline.external_delegation import delegation_observation, delegation_policy_from_request  # noqa: E402
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility  # noqa: E402
from te_msi.config.env import load_project_env  # noqa: E402
from te_msi.exposure.fast_tie import FastTIEEstimator  # noqa: E402
from te_msi.exposure.versioning import fast_tie_config_from_dict, load_fast_tie_config  # noqa: E402
from te_msi.pipeline.model_client import HFChatModelClient  # noqa: E402
from te_msi.utility.cache import JSONLCache  # noqa: E402


OPEN_DATASETS = {"wildchat", "sharegpt"}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _anchors(path: Path) -> dict[str, str]:
    return {
        str(row["sample_id"]): str(row.get("final_response") or row.get("cloud_response") or "")
        for row in _read_jsonl(path)
        if row.get("status", "ok") == "ok" and str(row.get("policy_name")) == "all_retain"
    }


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--all-retain-anchors", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--local-model-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--embedding-model-path", required=True)
    parser.add_argument("--open-utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--utility-cache", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[:args.limit]
    anchors = _anchors(Path(args.all_retain_anchors))
    missing = [str(row["sample_id"]) for row in rows if str(row.get("dataset", "")).lower() in OPEN_DATASETS and not anchors.get(str(row["sample_id"]))]
    if missing:
        raise ValueError(f"Missing all-retain anchors for {len(missing)} open-task rows")
    key = os.getenv(args.api_key_env, "")
    if not key:
        raise ValueError(f"{args.api_key_env} is required for open-task utility evaluation")
    judge = OperationalizeOpenUtilityJudge(
        api_key=key, model=args.open_utility_model,
        base_url=os.getenv(args.base_url_env) or None, cache=JSONLCache(args.utility_cache),
    )
    config = fast_tie_config_from_dict(load_fast_tie_config(), embedding_model_path=args.embedding_model_path)
    estimator = FastTIEEstimator(config)
    estimator.preload()
    client = HFChatModelClient(args.local_model_path, device=args.device, torch_dtype=args.torch_dtype, max_new_tokens=args.max_new_tokens)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.resume and output.exists():
        completed = {str(row.get("sample_id")) for row in _read_jsonl(output) if row.get("status") == "ok"}
    try:
        with output.open("a" if args.resume else "w", encoding="utf-8") as handle:
            for row in rows:
                sample_id = str(row["sample_id"])
                if sample_id in completed:
                    continue
                started = time.perf_counter()
                try:
                    policy = delegation_policy_from_request(row.get("information_units", []), "", name="all_local")
                    observation = delegation_observation(row.get("task") or {}, "", policy)
                    exposure = estimator.estimate(
                        task=row.get("task") or {}, information_units=row.get("information_units") or [],
                        allocation_policy=policy, cloud_observation=observation, minimal_cloud_request="",
                    ).to_dict()
                    final_response = client.generate(str(row.get("prompt") or ""))
                    utility = evaluate_dataset_utility(
                        row, final_response, reference_response=anchors.get(sample_id, ""),
                        open_judge=judge if str(row.get("dataset", "")).lower() in OPEN_DATASETS else None,
                    )
                    handle.write(json.dumps({
                        "status": "ok", "sample_id": sample_id, "dataset": row.get("dataset"),
                        "policy_name": "all_local", "prompt": row.get("prompt"), "task": row.get("task"),
                        "gold": row.get("gold"), "information_units": row.get("information_units", []),
                        "allocation_policy": policy, "cloud_observation": observation,
                        "minimal_cloud_request": "", "cloud_response": "", "final_response": final_response,
                        "reference_response": anchors.get(sample_id) if str(row.get("dataset", "")).lower() in OPEN_DATASETS else None,
                        "fast_tie": exposure, "utility": utility,
                        "system": {"cloud_calls": 0, "local_calls": 1, "elapsed_seconds": time.perf_counter() - started},
                        "metadata": {"implementation": "all_local_reference_v1", "local_model": args.local_model_path},
                    }, ensure_ascii=False) + "\n")
                    handle.flush()
                except Exception as exc:
                    if args.strict:
                        raise
                    handle.write(json.dumps({"status": "error", "sample_id": sample_id, "dataset": row.get("dataset"), "error": str(exc)}, ensure_ascii=False) + "\n")
                    handle.flush()
    finally:
        client.unload()


if __name__ == "__main__":
    main()
