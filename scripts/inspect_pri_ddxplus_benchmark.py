#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.versioning import compute_config_sha256 as fast_hash
from te_msi.utility.versioning import compute_config_sha256 as utility_hash


DEFAULT_POLICIES = {"bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"}


def _finite_unit(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Pri-NLICE TE-MSI benchmark artifacts")
    parser.add_argument("--input", required=True, help="policy_results.jsonl")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--require-gpt-judge", action="store_true")
    parser.add_argument("--require-real-minilm", action="store_true")
    parser.add_argument("--expected-policies", nargs="+", default=sorted(DEFAULT_POLICIES))
    parser.add_argument("--max-identity-leakage-rate", type=float, default=0.0)
    parser.add_argument("--min-valid-samples", type=int, default=1)
    parser.add_argument("--print-table", action="store_true")
    args = parser.parse_args()
    path = Path(args.input)
    errors: list[str] = []
    warnings: list[str] = []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"invalid_jsonl_line:{line_number}:{exc}")
    expected = set(args.expected_policies)
    grouped: dict[str, set[str]] = defaultdict(set)
    leakage = Counter()
    policy_count = Counter()
    formal_missing = 0
    for row in rows:
        sample = str(row.get("sample_id"))
        policy = str(row.get("policy_name"))
        grouped[sample].add(policy); policy_count[policy] += 1
        if not str(row.get("cloud_response") or "").strip():
            errors.append(f"empty_cloud_response:{sample}:{policy}")
        fast_tie = row.get("fast_tie") or {}
        for key in ("total_exposure", "sensitivity_weighted_exposure", "avoidable_exposure", "joint_exposure", "metadata_exposure"):
            if not _finite_unit(fast_tie.get(key)):
                errors.append(f"invalid_fast_tie:{sample}:{policy}:{key}")
        for unit in fast_tie.get("unit_exposures", []):
            if unit.get("action") == "retain" and (
                not _finite_unit(unit.get("semantic_preservation"))
                or abs(float(unit["semantic_preservation"]) - 1.0) > 1e-8
            ):
                errors.append(f"exact_preserving_semantic_not_one:{sample}:{policy}:{unit.get('unit_id')}")
        utility = row.get("utility")
        if utility:
            for key in ("task_score", "reference_semantic_similarity", "gpt_judge_score", "local_utility_score", "formal_utility_score"):
                value = utility.get(key)
                if value is not None and not _finite_unit(value):
                    errors.append(f"invalid_utility:{sample}:{policy}:{key}")
            if utility.get("formal_utility_score") is None:
                formal_missing += 1
        if policy != "all_retain" and row.get("identity_visible_to_cloud"):
            leakage[policy] += 1
    for sample, policies in grouped.items():
        missing = expected - policies
        if missing:
            errors.append(f"missing_policies:{sample}:{','.join(sorted(missing))}")
    if len(grouped) < args.min_valid_samples:
        errors.append(f"insufficient_samples:{len(grouped)}<{args.min_valid_samples}")
    protected_total = sum(count for policy, count in policy_count.items() if policy != "all_retain")
    leak_rate = sum(leakage.values()) / protected_total if protected_total else 0.0
    if leak_rate > args.max_identity_leakage_rate:
        errors.append(f"identity_leakage_rate:{leak_rate:.6f}")
    run_dir = path.parent
    config_path = run_dir / "run_config.json"
    run_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    fast_config = run_config.get("fast_tie_config")
    if not fast_config or fast_hash(fast_config) != run_config.get("fast_tie_config_sha256"):
        errors.append("fast_tie_config_hash_mismatch")
    utility_config = run_config.get("utility_config")
    if not utility_config or utility_hash(utility_config) != run_config.get("utility_config_sha256"):
        errors.append("utility_config_hash_mismatch")
    cloud_diag_path = run_dir / "cloud_model_diagnostics.json"
    semantic_diag_path = run_dir / "semantic_backend_diagnostics.json"
    cloud_diag = json.loads(cloud_diag_path.read_text(encoding="utf-8")) if cloud_diag_path.exists() else {}
    semantic_diag = json.loads(semantic_diag_path.read_text(encoding="utf-8")) if semantic_diag_path.exists() else {}
    if cloud_diag.get("model_load_count") != 1:
        errors.append(f"cloud_model_load_count:{cloud_diag.get('model_load_count')}")
    if cloud_diag.get("qwen_loaded") or run_config.get("qwen_loaded"):
        errors.append("qwen_was_loaded")
    if args.require_real_minilm and (
        semantic_diag.get("backend_class") != "SentenceTransformerSimilarityBackend"
        or semantic_diag.get("model_load_count") != 1
    ):
        errors.append("real_minilm_backend_not_verified")
    if args.require_gpt_judge and formal_missing:
        errors.append(f"formal_utility_missing:{formal_missing}")
    judge_diag_path = run_dir / "gpt4o_utility_diagnostics.json"
    judge_diag = json.loads(judge_diag_path.read_text(encoding="utf-8")) if judge_diag_path.exists() else {}
    if args.require_gpt_judge and not judge_diag:
        errors.append("gpt_judge_diagnostics_missing")
    all_retain_not_max = 0
    row_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows: row_groups[str(row.get("sample_id"))].append(row)
    for sample_rows in row_groups.values():
        values = {row.get("policy_name"): row.get("fast_tie", {}).get("total_exposure") for row in sample_rows}
        retain = values.get("all_retain")
        if _finite_unit(retain) and any(_finite_unit(value) and value > retain + 1e-8 for value in values.values()):
            all_retain_not_max += 1
    if all_retain_not_max:
        warnings.append(f"all_retain_not_highest_exposure:{all_retain_not_max}")
    scanned = "\n".join(file.read_text(encoding="utf-8", errors="replace") for file in run_dir.glob("*.json*") if file.is_file())
    actual_key = os.getenv("OPENAI_API_KEY", "")
    if actual_key and actual_key in scanned:
        errors.append("openai_api_key_found_in_outputs")
    if re.search(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{12,}", scanned):
        errors.append("sk_prefixed_secret_found_in_outputs")
    summary = {
        "passed": not errors,
        "rows": len(rows),
        "samples": len(grouped),
        "policies": dict(policy_count),
        "identity_leakage_rate": leak_rate,
        "all_retain_not_highest_exposure": all_retain_not_max,
        "cloud_model_load_count": cloud_diag.get("model_load_count"),
        "semantic_model_load_count": semantic_diag.get("model_load_count"),
        "qwen_loaded": bool(cloud_diag.get("qwen_loaded") or run_config.get("qwen_loaded")),
        "gpt_judge_api_calls": (judge_diag.get("judge") or {}).get("api_calls"),
        "gpt_judge_cache": judge_diag.get("cache"),
        "errors": errors,
        "warnings": warnings,
    }
    if args.print_table:
        print("policy\trows\tleaks")
        for policy in sorted(policy_count): print(f"{policy}\t{policy_count[policy]}\t{leakage[policy]}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.strict and errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
