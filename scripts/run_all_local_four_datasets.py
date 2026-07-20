#!/usr/bin/env python
"""Run the paired All-Local reference on the frozen four-dataset benchmark.

The script deliberately reuses ``run_all_local_reference.py`` so that All-Local
uses the same frozen rows, Fast-TIE estimator, official closed-set utility, and
open-set utility judge as the other benchmark methods.  For open datasets the
All-Retain policy results are required as the frozen reference responses.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SCRIPT = ROOT / "scripts" / "run_all_local_reference.py"
OPEN_DATASETS = {"wildchat", "sharegpt"}
DATASET_DIRS = {
    "medqa": "p0_full_medqa_seed20260719",
    "casehold": "p0_full_casehold_seed20260719",
    "wildchat": "p0_full_wildchat_seed20260719",
    "sharegpt": "p0_full_sharegpt_seed20260719",
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def anchor_ids(path: Path) -> set[str]:
    return {
        str(row.get("sample_id"))
        for row in read_jsonl(path)
        if row.get("status", "ok") == "ok"
        and str(row.get("policy_name")) == "all_retain"
        and str(row.get("final_response") or row.get("cloud_response") or "")
    }


def summarize(path: Path, expected_rows: int) -> dict:
    rows = read_jsonl(path)
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    error_rows = [row for row in rows if row.get("status") == "error"]

    ties = [
        float(row["fast_tie"]["total_exposure"])
        for row in ok_rows
        if isinstance(row.get("fast_tie"), dict)
        and row["fast_tie"].get("total_exposure") is not None
    ]
    utilities = [
        float(row["utility"]["utility"])
        for row in ok_rows
        if isinstance(row.get("utility"), dict)
        and row["utility"].get("utility") is not None
    ]
    passed = [
        float(bool(row["utility"].get("passed")))
        for row in ok_rows
        if isinstance(row.get("utility"), dict)
        and row["utility"].get("passed") is not None
    ]
    elapsed = [
        float(row["system"].get("elapsed_seconds"))
        for row in ok_rows
        if isinstance(row.get("system"), dict)
        and row["system"].get("elapsed_seconds") is not None
    ]
    return {
        "expected_rows": expected_rows,
        "rows_written": len(rows),
        "successful_rows": len(ok_rows),
        "error_rows": len(error_rows),
        "complete": len(ok_rows) == expected_rows and not error_rows,
        "mean_utility": mean(utilities) if utilities else None,
        "utility_pass_rate": mean(passed) if passed else None,
        "mean_fast_tie": mean(ties) if ties else None,
        "mean_local_seconds": mean(elapsed) if elapsed else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--anchors-root", default="outputs")
    parser.add_argument(
        "--output-root",
        default="outputs/deepseek_v4pro_nonthinking_all_local_qwen7b_full",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASET_DIRS),
        default=list(DATASET_DIRS),
    )
    parser.add_argument("--local-model-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--embedding-model-path", required=True)
    parser.add_argument("--open-utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    anchors_root = Path(args.anchors_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path, Path, Path]] = []
    preflight_errors: list[str] = []
    for dataset in args.datasets:
        dataset_dir = data_root / DATASET_DIRS[dataset]
        input_path = dataset_dir / "frozen_samples.jsonl"
        anchor_path = anchors_root / f"deepseek_v4pro_nonthinking_all_retain_{dataset}" / "policy_results.jsonl"
        output_path = output_root / dataset / "results.jsonl"
        if not input_path.exists():
            preflight_errors.append(f"{dataset}: missing input {input_path}")
            continue
        if not anchor_path.exists():
            preflight_errors.append(f"{dataset}: missing All-Retain anchors {anchor_path}")
            continue
        rows = read_jsonl(input_path)
        if dataset in OPEN_DATASETS:
            missing = {
                str(row.get("sample_id"))
                for row in rows
                if str(row.get("sample_id")) not in anchor_ids(anchor_path)
            }
            if missing:
                preflight_errors.append(
                    f"{dataset}: All-Retain anchors cover "
                    f"{len(rows) - len(missing)}/{len(rows)} rows; "
                    f"finish All-Retain before formal All-Local evaluation"
                )
                continue
        jobs.append((dataset, input_path, anchor_path, output_path))

    if preflight_errors:
        print("All-Local preflight failed:")
        for message in preflight_errors:
            print(f"- {message}")
        print("Run only datasets with complete anchors using --datasets, or finish All-Retain first.")
        return 2

    summaries: dict[str, dict] = {}
    failed_datasets: list[str] = []
    for dataset, input_path, anchor_path, output_path in jobs:
        utility_cache = output_root / dataset / "utility_cache.jsonl"
        command = [
            sys.executable,
            str(REFERENCE_SCRIPT),
            "--input", str(input_path),
            "--all-retain-anchors", str(anchor_path),
            "--output", str(output_path),
            "--local-model-path", args.local_model_path,
            "--device", args.device,
            "--torch-dtype", args.torch_dtype,
            "--max-new-tokens", str(args.max_new_tokens),
            "--embedding-model-path", args.embedding_model_path,
            "--open-utility-model", args.open_utility_model,
            "--api-key-env", args.api_key_env,
            "--base-url-env", args.base_url_env,
            "--utility-cache", str(utility_cache),
        ]
        if args.resume:
            command.append("--resume")
        if args.strict:
            command.append("--strict")
        print(f"[all-local] starting {dataset}: {' '.join(command)}", flush=True)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        summaries[dataset] = summarize(output_path, len(read_jsonl(input_path)))
        if completed.returncode != 0 or not summaries[dataset]["complete"]:
            failed_datasets.append(dataset)
            print(f"[all-local] {dataset} incomplete (returncode={completed.returncode})", flush=True)
            if args.stop_on_error:
                break

    report = {
        "status": "ok" if not failed_datasets else "incomplete",
        "datasets": summaries,
        "failed_datasets": failed_datasets,
        "local_model": args.local_model_path,
        "max_new_tokens": args.max_new_tokens,
        "protocol": {
            "frozen_input": True,
            "all_retain_reference_for_open_tasks": True,
            "same_fast_tie_estimator": True,
            "same_utility_judge": True,
            "cloud_calls": 0,
        },
    }
    report_path = output_root / "all_local_summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if not failed_datasets else 1


if __name__ == "__main__":
    raise SystemExit(main())
