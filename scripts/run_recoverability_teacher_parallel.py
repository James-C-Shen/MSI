#!/usr/bin/env python3
"""Run the compact Recoverability Teacher safely across one GPU per dataset.

Each worker owns an isolated output/cache directory.  On success, compact
shards are copied into the canonical Teacher root and the private,
content-addressed candidate dictionaries are merged.  This avoids concurrent
writes to an attack cache or dictionary while preserving the normal downstream
directory layout: ``<output-dir>/<partition>/<dataset>/shard_*.{...}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.compact_teacher_store import CandidateDictionary, validate_done_marker
from te_msi.audit.recoverability_gbt_split import PARTITIONS


DATASETS = ("casehold", "medqa", "sharegpt", "wildchat")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree(source: Path, destination: Path) -> int:
    """Merge completed worker shards, refusing to overwrite a different file."""
    copied = 0
    if not source.is_dir():
        return copied
    for source_path in sorted(source.rglob("*")):
        relative = source_path.relative_to(source)
        destination_path = destination / relative
        if source_path.is_dir():
            destination_path.mkdir(parents=True, exist_ok=True)
            continue
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        if destination_path.exists():
            if _sha256(source_path) != _sha256(destination_path):
                raise RuntimeError(
                    f"Refusing to overwrite incompatible merged file: {destination_path}"
                )
            continue
        shutil.copy2(source_path, destination_path)
        copied += 1
    return copied


def _completed_targets(worker_roots: Iterable[Path], partition: str) -> int:
    total = 0
    for worker_root in worker_roots:
        for done_path in (worker_root / partition).rglob("shard_*.done.json"):
            check = validate_done_marker(done_path)
            if check["valid"]:
                total += int(check["done"]["completed_target_count"])
    return total


def _merge_candidate_dictionaries(worker_roots: Iterable[Path], output_root: Path) -> int:
    merged = CandidateDictionary()
    for worker_root in worker_roots:
        source = worker_root / "private" / "candidate_dictionary.jsonl.gz"
        if not source.is_file():
            continue
        for record in CandidateDictionary.load_private(source).records():
            candidate_id = merged.add(
                record["normalized_candidate"],
                category=record["canonical_category"],
                pool_source=record["pool_source"],
                pool_version=record["pool_version"],
            )
            if candidate_id != int(record["candidate_id"]):
                raise RuntimeError("Candidate dictionary ID changed during merge")
    merged.write_private(output_root / "private" / "candidate_dictionary.jsonl.gz")
    return len(merged)


def _command(args: argparse.Namespace, dataset: str, worker_root: Path) -> list[str]:
    command = [
        sys.executable, "scripts/run_recoverability_teacher_compact.py",
        "--input", args.input,
        "--candidate-pools", args.candidate_pools,
        "--split-artifact", args.split_artifact,
        "--partition", args.partition,
        "--dataset", dataset,
        "--shard-size", str(args.shard_size),
        "--candidate-count", str(args.candidate_count),
        "--attacker-profile", args.attacker_profile,
        "--locator-mode", args.locator_mode,
        "--target-leakage-policy", args.target_leakage_policy,
        "--model-path", args.model_path,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--attacker-batch-size", str(args.attacker_batch_size),
        "--output-dir", str(worker_root),
        "--cache-dir", str(worker_root / "private" / "cache"),
    ]
    if args.max_targets is not None:
        command.extend(("--max-targets", str(args.max_targets)))
    if args.policy_names:
        command.extend(("--policy-names", *args.policy_names))
    if args.sample_ids:
        command.extend(("--sample-ids", *args.sample_ids))
    if args.resume:
        command.append("--resume")
    if args.no_progress:
        command.append("--no-progress")
    if not args.strict:
        command.append("--no-strict")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--candidate-pools", required=True)
    parser.add_argument("--split-artifact", required=True)
    parser.add_argument("--partition", required=True, choices=PARTITIONS)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpus", required=True, nargs="+", help="Physical GPU IDs; one is assigned to each dataset worker")
    parser.add_argument("--datasets", nargs="*", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--locator-mode", default="request_only", choices=("request_only", "masked_source"))
    parser.add_argument("--target-leakage-policy", choices=("error", "skip"), default="error")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--attacker-batch-size", type=int, default=1)
    parser.add_argument("--max-targets", type=int)
    parser.add_argument("--policy-names", nargs="*")
    parser.add_argument("--sample-ids", nargs="*")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--status-interval", type=float, default=30.0)
    args = parser.parse_args()

    datasets = list(dict.fromkeys(args.datasets))
    if not datasets:
        raise SystemExit("At least one dataset is required")
    if len(args.gpus) < len(datasets):
        raise SystemExit(f"Need at least {len(datasets)} GPU IDs for {len(datasets)} dataset workers")

    output_root = Path(args.output_dir)
    workers_root = output_root.parent / f"{output_root.name}_workers" / args.partition
    worker_roots = [workers_root / dataset for dataset in datasets]
    logs_root = output_root / "logs" / "parallel" / args.partition
    logs_root.mkdir(parents=True, exist_ok=True)
    processes: list[tuple[str, str, Path, subprocess.Popen[str], object]] = []
    for dataset, gpu, worker_root in zip(datasets, args.gpus, worker_roots):
        worker_root.mkdir(parents=True, exist_ok=True)
        log_handle = (logs_root / f"{dataset}.log").open("a", encoding="utf-8")
        environment = dict(**__import__("os").environ, CUDA_VISIBLE_DEVICES=str(gpu))
        process = subprocess.Popen(
            _command(args, dataset, worker_root), cwd=ROOT, env=environment,
            stdout=log_handle, stderr=subprocess.STDOUT, text=True,
        )
        processes.append((dataset, str(gpu), worker_root, process, log_handle))
        print(f"[parallel-teacher] start dataset={dataset} gpu={gpu} pid={process.pid}", flush=True)

    while any(process.poll() is None for _, _, _, process, _ in processes):
        states = ", ".join(
            f"{dataset}:" + ("running" if process.poll() is None else f"exit={process.returncode}")
            for dataset, _, _, process, _ in processes
        )
        print(
            f"[parallel-teacher] completed_targets={_completed_targets(worker_roots, args.partition)} {states}",
            flush=True,
        )
        time.sleep(max(1.0, args.status_interval))

    failures: list[str] = []
    for dataset, gpu, worker_root, process, log_handle in processes:
        log_handle.close()
        if process.returncode:
            failures.append(f"{dataset} on GPU {gpu}: exit={process.returncode}; log={logs_root / (dataset + '.log')}")
    if failures:
        raise SystemExit("Worker failure(s):\n" + "\n".join(failures))

    copied = 0
    for dataset, worker_root in zip(datasets, worker_roots):
        copied += _copy_tree(worker_root / args.partition / dataset, output_root / args.partition / dataset)
    dictionary_size = _merge_candidate_dictionaries(worker_roots, output_root)
    manifest = {
        "partition": args.partition,
        "datasets": datasets,
        "gpus": args.gpus[:len(datasets)],
        "worker_roots": [str(path) for path in worker_roots],
        "completed_targets": _completed_targets(worker_roots, args.partition),
        "merged_files": copied,
        "candidate_dictionary_size": dictionary_size,
    }
    path = output_root / "safe" / f"parallel_{args.partition}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
