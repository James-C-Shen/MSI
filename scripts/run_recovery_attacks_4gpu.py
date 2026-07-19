#!/usr/bin/env python
"""Run one local recovery attacker per dataset on independent GPUs.

The launcher keeps the existing single-process runner unchanged.  It splits
the already-built attack input by ``dataset``, starts one child process per
dataset/GPU assignment, polls their JSONL output files, and merges the
results after all children finish.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.io_utils import read_records, write_jsonl


DEFAULT_DATASETS = ("casehold", "medqa", "sharegpt", "wildchat")


def _parse_dataset_gpu(values: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"invalid dataset/GPU mapping {item!r}; use DATASET=GPU, e.g. casehold=2"
            )
        dataset, gpu = item.split("=", 1)
        dataset = dataset.strip().lower()
        gpu = gpu.strip()
        if not dataset or not gpu:
            raise argparse.ArgumentTypeError(
                f"invalid dataset/GPU mapping {item!r}; use DATASET=GPU"
            )
        if dataset in mapping:
            raise argparse.ArgumentTypeError(f"duplicate GPU mapping for dataset {dataset!r}")
        mapping[dataset] = gpu
    return mapping


def _count_statuses(path: Path) -> tuple[int, int]:
    """Return (successful, failed) records in the primary child output.

    ``run_recovery_attacks.py`` also mirrors failed records into a separate
    ``*_errors.jsonl`` diagnostic file.  That file must not be added to the
    primary output count, or progress would appear to exceed the input size.
    """
    if not path.exists():
        return 0, 0
    successful = failed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                status = json.loads(line).get("status")
            except json.JSONDecodeError:
                failed += 1
                continue
            if status == "ok":
                successful += 1
            else:
                failed += 1
    return successful, failed


def _write_split(path: Path, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, records)


def _merge_jsonl(paths: list[Path], destination: Path) -> int:
    """Merge child JSONL files, de-duplicating by attack_id when available."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    count = 0
    with destination.open("w", encoding="utf-8") as output:
        for path in paths:
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        # Preserve malformed diagnostic lines instead of
                        # silently dropping them; the scorer can report them.
                        output.write(line)
                        count += 1
                        continue
                    attack_id = str(record.get("attack_id", ""))
                    if attack_id and attack_id in seen:
                        continue
                    if attack_id:
                        seen.add(attack_id)
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
    return count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-input", required=True, help="Combined attack_inputs.jsonl")
    parser.add_argument(
        "--dataset-gpu",
        nargs="+",
        required=True,
        metavar="DATASET=GPU",
        help="One mapping per dataset, e.g. casehold=2 medqa=4 sharegpt=6 wildchat=7",
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), choices=DEFAULT_DATASETS)
    parser.add_argument("--model", required=True, help="Local HF attacker model path")
    parser.add_argument("--python", default=sys.executable, help="Python executable for child processes")
    parser.add_argument("--attack-type", choices=["both", "type_wise", "span_wise"], default="both")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda", help="Device inside each child; usually cuda")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    datasets = list(dict.fromkeys(dataset.lower() for dataset in args.datasets))
    mapping = _parse_dataset_gpu(args.dataset_gpu)
    missing = [dataset for dataset in datasets if dataset not in mapping]
    if missing:
        raise SystemExit("missing --dataset-gpu mapping for: " + ", ".join(missing))
    duplicate_gpus = [gpu for gpu in mapping.values() if list(mapping.values()).count(gpu) > 1]
    if duplicate_gpus:
        raise SystemExit("each dataset must use a distinct GPU; repeated GPU(s): " + ", ".join(sorted(set(duplicate_gpus))))

    records, skipped = read_records(args.attack_input, strict=True)
    if args.attack_type != "both":
        records = [record for record in records if record.get("attack_type") == args.attack_type]
    by_dataset: dict[str, list[dict[str, Any]]] = {dataset: [] for dataset in datasets}
    for record in records:
        dataset = str(record.get("dataset", "")).lower()
        if dataset in by_dataset:
            by_dataset[dataset].append(record)

    output_root = Path(args.output_root)
    cache_root = Path(args.cache_root)
    split_root = output_root / "input_by_dataset"
    log_root = output_root / "logs"
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    split_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    child_script = ROOT / "scripts" / "run_recovery_attacks.py"
    children: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        split_path = split_root / f"{dataset}.jsonl"
        _write_split(split_path, by_dataset[dataset])
        dataset_output = output_root / dataset
        dataset_cache = cache_root / dataset
        dataset_output.mkdir(parents=True, exist_ok=True)
        dataset_cache.mkdir(parents=True, exist_ok=True)
        log_path = log_root / f"{dataset}.log"
        log_handle = log_path.open("a", encoding="utf-8")
        child_env = os.environ.copy()
        child_env["CUDA_VISIBLE_DEVICES"] = mapping[dataset]
        command = [
            args.python,
            str(child_script),
            "--attack-input", str(split_path),
            "--attack-type", args.attack_type,
            "--backend-a", "hf",
            "--model-a", args.model,
            "--device-a", args.device,
            "--dtype-a", args.dtype,
            "--temperature", str(args.temperature),
            "--max-tokens", str(args.max_tokens),
            "--seed", str(args.seed),
            "--max-retries", str(args.max_retries),
            "--cache-dir", str(dataset_cache),
            "--output-dir", str(dataset_output),
            "--resume" if args.resume else "--no-resume",
        ]
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=child_env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        children[dataset] = {
            "process": process,
            "log_handle": log_handle,
            "input": split_path,
            "output": dataset_output / "attacker_a_outputs.jsonl",
            "errors": dataset_output / "attacker_a_outputs_errors.jsonl",
            "records": len(by_dataset[dataset]),
            "gpu": mapping[dataset],
            "pid": process.pid,
        }
        print(f"[launch] {dataset:8s} GPU={mapping[dataset]} PID={process.pid} records={len(by_dataset[dataset])}", flush=True)

    started = time.monotonic()
    interrupted = False
    try:
        while True:
            statuses = []
            all_done = True
            for dataset in datasets:
                item = children[dataset]
                process = item["process"]
                success, errors = _count_statuses(item["output"])
                processed = success + errors
                total = item["records"]
                state = "done" if process.poll() is not None else "running"
                if process.poll() is None:
                    all_done = False
                statuses.append(f"{dataset} GPU{item['gpu']} {processed}/{total} (ok={success},err={errors},{state})")
            elapsed = int(time.monotonic() - started)
            print(f"[progress {elapsed:>5}s] " + " | ".join(statuses), flush=True)
            if all_done:
                break
            time.sleep(max(0.5, args.poll_seconds))
    except KeyboardInterrupt:
        interrupted = True
        print("\n[interrupt] stopping child processes...", flush=True)
        for item in children.values():
            process = item["process"]
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    finally:
        for item in children.values():
            item["process"].wait()
            item["log_handle"].close()

    output_paths = [children[dataset]["output"] for dataset in datasets]
    error_paths = [children[dataset]["errors"] for dataset in datasets]
    merged_output = _merge_jsonl(output_paths, output_root / "attacker_a_outputs.jsonl")
    merged_errors = _merge_jsonl(error_paths, output_root / "attacker_a_outputs_errors.jsonl")
    snapshot = {
        "attack_input": str(args.attack_input),
        "attack_type": args.attack_type,
        "model": args.model,
        "datasets": datasets,
        "dataset_gpu": {dataset: mapping[dataset] for dataset in datasets},
        "input_records": len(records),
        "input_skips": len(skipped),
        "merged_output_records": merged_output,
        "merged_error_records": merged_errors,
        "interrupted": interrupted,
        "children": {
            dataset: {
                "pid": children[dataset]["pid"],
                "gpu": children[dataset]["gpu"],
                "records": children[dataset]["records"],
                "returncode": children[dataset]["process"].returncode,
                "output": str(children[dataset]["output"]),
                "errors": str(children[dataset]["errors"]),
                "log": str(log_root / f"{dataset}.log"),
            }
            for dataset in datasets
        },
    }
    (output_root / "parallel_config_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(snapshot, ensure_ascii=False, indent=2), flush=True)
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
