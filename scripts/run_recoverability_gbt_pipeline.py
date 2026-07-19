#!/usr/bin/env python3
"""Resumable stage runner for Compact Teacher and formal Recoverability GBT v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
PARTITIONS = ("teacher_calibration", "student_train", "student_validation", "student_test")
STAGES = (
    "inventory", "compact-smoke", "storage-estimate", "teacher-calibration", "fit-temperature",
    "student-train-teacher", "student-validation-teacher", "train-gbt", "freeze-gbt",
    "student-test-teacher", "evaluate-gbt", "integrate", "regression", "acceptance", "all",
)
SMOKE_SAMPLE_IDS = (
    "casehold_2691", "casehold_568", "medqa_600", "medqa_190",
    "sharegpt_9mpoVuF", "sharegpt_5W7JW6s",
    "wildchat_03252f6a9829b387dd9ae4aaa0ae75fc",
    "wildchat_0344c5566aaea9817f4bddaf335a09c1",
)


def _run(command: list[str], *, dry_run: bool, capture: bool = False) -> subprocess.CompletedProcess | None:
    print("[pipeline] " + " ".join(command), flush=True)
    if dry_run:
        return None
    return subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=capture)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--input", default="outputs/operationalize_dm_four_benchmark/policy_results.jsonl")
    parser.add_argument("--candidate-pools", default="outputs/recoverability_gbt_teacher_v1/candidate_pool.json")
    parser.add_argument("--candidate-universe", default="configs/recoverability_candidate_universe_v1.json")
    parser.add_argument("--split", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--temperature", default="configs/recoverability_teacher_temperature_v1.json")
    parser.add_argument("--teacher-output", default="outputs/recoverability_teacher_c16_compact_v1")
    parser.add_argument("--gbt-output", default="outputs/recoverability_gbt_v1")
    parser.add_argument("--model-dir", default="models/recoverability_gbt_v1")
    parser.add_argument("--model-path", default="/home/shenchenxi/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument(
        "--teacher-gpus", nargs="+",
        help="Physical GPU IDs. When supplied, run one isolated Teacher worker per dataset in parallel.",
    )
    parser.add_argument(
        "--smoke-max-targets", type=int, default=32,
        help="Maximum compact-smoke targets per dataset; used to make the disk gate representative.",
    )
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--locator-mode", default="request_only")
    parser.add_argument(
        "--target-leakage-policy", choices=("error", "skip"), default="skip",
        help="Keep the prompt-leakage guard enabled; exclude only invalid Teacher rows when set to skip.",
    )
    parser.add_argument("--partition", choices=PARTITIONS)
    parser.add_argument("--dataset", choices=("medqa", "casehold", "sharegpt", "wildchat"))
    parser.add_argument("--sample-ids", nargs="*")
    parser.add_argument("--policy-names", nargs="*")
    parser.add_argument("--max-targets", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def _teacher_command(args, partition: str, *, smoke: bool = False) -> list[str]:
    output = str(Path(args.teacher_output) / "compact_smoke") if smoke else args.teacher_output
    if args.teacher_gpus:
        command = [
            PYTHON, "scripts/run_recoverability_teacher_parallel.py",
            "--input", args.input, "--candidate-pools", args.candidate_pools,
            "--split-artifact", args.split, "--partition", partition,
            "--shard-size", str(32 if smoke else args.shard_size),
            "--candidate-count", str(args.candidate_count), "--attacker-profile", args.attacker_profile,
            "--locator-mode", args.locator_mode, "--model-path", args.model_path,
            "--dtype", args.dtype, "--attacker-batch-size", "1", "--output-dir", output,
            "--gpus", *args.teacher_gpus,
        ]
        if args.dataset:
            command.extend(("--datasets", args.dataset))
    else:
        command = [
            PYTHON, "scripts/run_recoverability_teacher_compact.py",
            "--input", args.input, "--candidate-pools", args.candidate_pools,
            "--split-artifact", args.split, "--partition", partition,
            "--shard-size", str(32 if smoke else args.shard_size),
            "--candidate-count", str(args.candidate_count), "--attacker-profile", args.attacker_profile,
            "--locator-mode", args.locator_mode, "--model-path", args.model_path,
            "--device", args.device, "--dtype", args.dtype, "--attacker-batch-size", "1",
            "--output-dir", output,
        ]
        if args.dataset:
            command.extend(("--dataset", args.dataset))
    command.extend(("--target-leakage-policy", args.target_leakage_policy))
    # The historical fixed IDs can disappear from a regenerated split.  A bounded,
    # per-dataset smoke run is instead representative of the current corpus.
    samples = args.sample_ids or (SMOKE_SAMPLE_IDS if smoke and not args.teacher_gpus else None)
    policies = args.policy_names or (["all_retain", "privacy_first"] if smoke else None)
    if samples:
        command.extend(("--sample-ids", *samples))
    if policies:
        command.extend(("--policy-names", *policies))
    if smoke:
        command.extend(("--max-targets", str(args.smoke_max_targets)))
    elif args.max_targets:
        command.extend(("--max-targets", str(args.max_targets)))
    if args.resume:
        command.append("--resume")
    if args.no_progress:
        command.append("--no-progress")
    return command


def _labels_and_features(args, partition: str) -> list[list[str]]:
    root = str(Path(args.teacher_output) / partition)
    return [
        [PYTHON, "scripts/apply_recoverability_teacher_temperature_compact.py", "--partition-root", root,
         "--temperature-artifact", args.temperature, *( ["--resume"] if args.resume else [])],
        [PYTHON, "scripts/build_recoverability_gbt_features_compact.py", "--partition-root", root,
         "--policy-results", args.input, "--candidate-universe", args.candidate_universe,
         "--attacker-profile", args.attacker_profile, *( ["--resume"] if args.resume else [])],
    ]


def main() -> int:
    args = build_parser().parse_args()
    if args.candidate_count != 16 and args.stage not in {"inventory", "compact-smoke"}:
        raise SystemExit("Formal Recoverability GBT v1 requires --candidate-count 16")
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    model = str(Path(args.model_dir) / "recoverability_gbt_v1.joblib")
    requested = list(STAGES[:-1]) if args.stage == "all" else [args.stage]
    for stage in requested:
        print(f"[pipeline] stage={stage}", flush=True)
        if stage == "inventory":
            inventory = ROOT / "docs/recoverability_compact_teacher_inventory.md"
            if not inventory.is_file():
                raise SystemExit(f"Inventory is missing: {inventory}")
        elif stage == "compact-smoke":
            _run(_teacher_command(args, "student_validation", smoke=True), dry_run=args.dry_run)
            smoke_root = str(Path(args.teacher_output) / "compact_smoke")
            smoke_temperature = str(Path(smoke_root) / "safe" / "temperature_smoke.json")
            _run([
                PYTHON, "scripts/calibrate_recoverability_teacher_compact.py",
                "--teacher-calibration-root", str(Path(smoke_root) / "student_validation"),
                "--output", smoke_temperature, "--attacker-profile", args.attacker_profile,
                "--model-revision", str(Path(args.model_path).resolve()),
                "--split-hash", split["split_hash"], "--candidate-count", "16", "--min-support", "2",
                *( ["--resume"] if args.resume else []),
            ], dry_run=args.dry_run)
            for command in (
                [PYTHON, "scripts/apply_recoverability_teacher_temperature_compact.py",
                 "--partition-root", str(Path(smoke_root) / "student_validation"),
                 "--temperature-artifact", smoke_temperature, *( ["--resume"] if args.resume else [])],
                [PYTHON, "scripts/build_recoverability_gbt_features_compact.py",
                 "--partition-root", str(Path(smoke_root) / "student_validation"),
                 "--policy-results", args.input, "--candidate-universe", args.candidate_universe,
                 "--attacker-profile", args.attacker_profile, *( ["--resume"] if args.resume else [])],
            ):
                _run(command, dry_run=args.dry_run)
            _run([PYTHON, "scripts/check_recovery_teacher_shards.py", "--root", smoke_root, "--strict"], dry_run=args.dry_run)
        elif stage == "storage-estimate":
            _run([
                PYTHON, "scripts/estimate_recovery_teacher_storage.py", "--compact-root",
                str(Path(args.teacher_output) / "compact_smoke"), "--output-dir", args.teacher_output,
            ], dry_run=args.dry_run)
        elif stage == "teacher-calibration":
            _run(_teacher_command(args, "teacher_calibration"), dry_run=args.dry_run)
        elif stage == "fit-temperature":
            _run([
                PYTHON, "scripts/calibrate_recoverability_teacher_compact.py",
                "--teacher-calibration-root", str(Path(args.teacher_output) / "teacher_calibration"),
                "--output", args.temperature, "--attacker-profile", args.attacker_profile,
                "--model-revision", str(Path(args.model_path).resolve()),
                "--split-hash", split["split_hash"], "--candidate-count", "16",
                *( ["--resume"] if args.resume else []),
            ], dry_run=args.dry_run)
            for command in _labels_and_features(args, "teacher_calibration"):
                _run(command, dry_run=args.dry_run)
        elif stage in {"student-train-teacher", "student-validation-teacher", "student-test-teacher"}:
            partition = {
                "student-train-teacher": "student_train",
                "student-validation-teacher": "student_validation",
                "student-test-teacher": "student_test",
            }[stage]
            if args.partition and args.partition != partition:
                continue
            _run(_teacher_command(args, partition), dry_run=args.dry_run)
            for command in _labels_and_features(args, partition):
                _run(command, dry_run=args.dry_run)
        elif stage == "train-gbt":
            _run([
                PYTHON, "scripts/train_recoverability_gbt.py", "--input", args.teacher_output,
                "--model-dir", args.model_dir, "--output-dir", args.gbt_output,
                "--split", args.split, "--temperature-artifact", args.temperature,
                "--teacher-model-profile", "Qwen2.5-7B-Instruct", "--attacker-profile", args.attacker_profile,
                "--candidate-count", "16", "--defer-test", *( ["--no-progress"] if args.no_progress else []),
            ], dry_run=args.dry_run)
        elif stage == "freeze-gbt":
            code = (
                "from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator; "
                f"e=GBTRecoverabilityEstimator.load({model!r}); print(e.metadata.artifact_hash)"
            )
            _run([PYTHON, "-c", code], dry_run=args.dry_run)
        elif stage == "evaluate-gbt":
            _run([
                PYTHON, "scripts/evaluate_recoverability_gbt_compact.py", "--model", model,
                "--train-features", str(Path(args.teacher_output) / "student_train"),
                "--test-features", str(Path(args.teacher_output) / "student_test"),
                "--output-dir", args.gbt_output,
            ], dry_run=args.dry_run)
        elif stage == "integrate":
            _run([
                PYTHON, "scripts/check_recoverability_gbt_runtime_compact.py", "--model", model,
                "--candidate-universe", args.candidate_universe,
                "--output", str(Path(args.gbt_output) / "integration_acceptance.json"),
                "--attacker-profile", args.attacker_profile,
            ], dry_run=args.dry_run)
        elif stage == "regression":
            completed = _run([PYTHON, "-m", "pytest", "-q"], dry_run=args.dry_run, capture=True)
            if completed is not None:
                path = Path(args.gbt_output) / "test_results.txt"; path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        elif stage == "acceptance":
            _run([
                PYTHON, "scripts/check_recoverability_gbt.py", "--model-dir", args.model_dir,
                "--output-dir", args.gbt_output, "--split", args.split,
                "--compact-root", args.teacher_output, "--strict",
            ], dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
