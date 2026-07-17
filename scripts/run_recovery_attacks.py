#!/usr/bin/env python
"""Run two independent generative recovery attackers with cache and resume."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from te_msi.audit.attack_backends import HFAttackBackend, OpenAICompatibleAttackBackend
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.io_utils import read_records
from te_msi.audit.runner import RecoveryAttackRunner
from te_msi.config.env import load_project_env


def _backend(kind: str, model: str, args: argparse.Namespace, suffix: str):
    if kind == "hf": return HFAttackBackend(model, device=getattr(args, f"device_{suffix}"), dtype=getattr(args, f"dtype_{suffix}"))
    key_name = getattr(args, f"api_key_env_{suffix}"); key = os.getenv(key_name, "")
    return OpenAICompatibleAttackBackend(model, api_key=key, base_url=getattr(args, f"base_url_{suffix}"), max_retries=args.max_retries)


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-input", required=True); parser.add_argument("--attack-type", choices=["both", "type_wise", "span_wise"], default="both")
    for suffix in ("a", "b"):
        parser.add_argument(f"--backend-{suffix}", choices=["hf", "openai-compatible"], required=suffix == "a")
        parser.add_argument(f"--model-{suffix}", required=suffix == "a"); parser.add_argument(f"--device-{suffix}", default="cuda")
        parser.add_argument(f"--dtype-{suffix}", default="bf16"); parser.add_argument(f"--base-url-{suffix}")
        parser.add_argument(f"--api-key-env-{suffix}", default="ATTACKER_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0); parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42); parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--cache-dir", required=True); parser.add_argument("--output-dir", required=True); parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if bool(args.backend_b) != bool(args.model_b): parser.error("--backend-b and --model-b must be provided together")
    records, skipped = read_records(args.attack_input, strict=True)
    if args.attack_type != "both": records = [record for record in records if record.get("attack_type") == args.attack_type]
    output = Path(args.output_dir); cache_dir = Path(args.cache_dir); output.mkdir(parents=True, exist_ok=True); cache_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    active = ["a"] + (["b"] if args.backend_b else [])
    for suffix in active:
        backend = _backend(getattr(args, f"backend_{suffix}"), getattr(args, f"model_{suffix}"), args, suffix)
        runner = RecoveryAttackRunner(backend, cache=AttackCache(cache_dir / f"attacker_{suffix}_cache.jsonl"), temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed, max_retries=args.max_retries)
        summaries[suffix] = runner.run(records, output / f"attacker_{suffix}_outputs.jsonl", resume=args.resume)
        if hasattr(backend, "unload"): backend.unload()
    snapshot = {"attack_input": args.attack_input, "attack_type": args.attack_type, "models": {suffix: getattr(args, f"model_{suffix}") for suffix in active}, "backends": {suffix: getattr(args, f"backend_{suffix}") for suffix in active}, "temperature": args.temperature, "max_tokens": args.max_tokens, "seed": args.seed, "input_records": len(records), "input_skips": len(skipped), "runs": summaries}
    (output / "config_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(snapshot, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
