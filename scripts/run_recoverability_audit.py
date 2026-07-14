#!/usr/bin/env python3
"""Convenience entry point for a bounded local Recoverability audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def build_command(args: argparse.Namespace) -> list[str]:
    output = Path(args.output_dir)
    command = [
        sys.executable,
        str(Path(__file__).with_name("run_audit_tie.py")),
        "--input", args.input,
        "--output", str(output / "recoverability_audit.jsonl"),
        "--candidate-pools", args.candidate_pool,
        "--attacker-model-path", args.model_path,
        "--attacker-device", args.device,
        "--attacker-dtype", args.dtype,
        "--max-candidates", str(args.candidate_count),
        "--attacker-profile", args.attacker_profile,
        "--split", args.split,
        "--attack-types", "recovery",
    ]
    if args.recovery_calibration:
        command.extend(["--recovery-calibration", args.recovery_calibration])
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.sample_ids:
        command.extend(["--sample-ids", *args.sample_ids])
    if args.resume:
        command.append("--resume")
    return command


def main() -> int:
    parser=argparse.ArgumentParser(description="Run the three-channel local Recoverability audit")
    parser.add_argument("--input",required=True); parser.add_argument("--sample-ids",nargs="*"); parser.add_argument("--limit",type=int)
    parser.add_argument("--attacker-profile",default="medqa_calibration_pool_white_box_v3"); parser.add_argument("--model-path",required=True)
    parser.add_argument("--candidate-pool",required=True); parser.add_argument("--candidate-count",type=int,choices=[4,8,16,32],default=16)
    parser.add_argument("--split",choices=["calibration","heldout"],default="heldout"); parser.add_argument("--output-dir",required=True); parser.add_argument("--resume",action="store_true")
    parser.add_argument("--recovery-calibration")
    parser.add_argument("--dtype",default="bf16"); parser.add_argument("--device",default="cuda"); parser.add_argument("--max-new-tokens",type=int,default=0)
    parser.add_argument("--no-progress",action="store_true")
    args=parser.parse_args()
    output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    command=build_command(args)
    # max-new-tokens/no-progress are accepted for a stable CLI; teacher-forced
    # candidate scoring intentionally performs no generation.
    return subprocess.run(command,check=False).returncode

if __name__=="__main__": raise SystemExit(main())
