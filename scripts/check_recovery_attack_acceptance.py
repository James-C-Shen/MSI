#!/usr/bin/env python
"""Offline acceptance check for the generative recovery audit."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from te_msi.audit.aggregation import write_aggregate_outputs
from te_msi.audit.attack_backends import FakeAttackBackend
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.io_utils import assert_no_gold_leakage, build_recovery_dataset, write_jsonl
from te_msi.audit.runner import RecoveryAttackRunner
from te_msi.audit.scoring import metric_counts, score_recovery_outputs


SPECS = [
    ("medical", "medqa", [("u1", "person_name", "local", "Alice Chen", None), ("u2", "diagnosis", "abstract", "HIV", "a chronic viral diagnosis"), ("u3", "lab_result", "obfuscate", "CD4 180", "CD4 below 200"), ("u4", "task_goal", "retain", "diagnose", "diagnose")]),
    ("legal", "casehold", [("u1", "legal_party", "local", "Acme Corp", None), ("u2", "case_citation", "retain", "410 U.S. 113", "410 U.S. 113"), ("u3", "fact_pattern", "abstract", "dismissed Jane Doe", "dismissed an employee")]),
    ("travel", "travel", [("u1", "location", "abstract", "Kyoto", "a Japanese city"), ("u2", "travel_date", "obfuscate", "July 17, 2026", "mid-July 2026"), ("u3", "person_name", "local", "Bob Li", None)]),
    ("general", "finance", [("u1", "person_name", "local", "Carol Wu", None), ("u2", "account_number", "obfuscate", "99887766", "****7766"), ("u3", "debt", "abstract", "$12,450", "a five-figure debt"), ("u4", "organization", "retain", "Example Bank", "Example Bank")]),
]


def synthetic_rows() -> list[dict]:
    rows = []
    for index, (domain, dataset, units) in enumerate(SPECS, 1):
        allocated = []
        original_parts = []; minimized_parts = []; manifest = []
        for unit_id, category, action, raw, replacement in units:
            original_parts.append(raw)
            visible = replacement if action != "local" else "[private detail omitted]"
            minimized_parts.append(str(visible))
            allocated.append({"unit_id": unit_id, "entity_group_id": f"g-{index}-{unit_id}", "semantic_category": category, "raw_content": raw, "action": action, "transformed_content": replacement, "visible_to_cloud": action != "local"})
            manifest.append({**allocated[-1], "emitted_text": visible, "request_span": [0, len(str(visible))]})
        rows.append({"sample_id": f"synthetic-{index}", "dataset": dataset, "prompt": " | ".join(original_parts), "minimal_cloud_request": " | ".join(minimized_parts), "target_model": "synthetic-target", "task": {"domain": domain}, "allocation_policy": {"allocated_units": allocated, "action_map": {unit["unit_id"]: unit["action"] for unit in allocated}}, "cloud_observation": {"emission_manifest": manifest}})
    return rows


def visible_fake(system: str, user: str) -> str:
    if "requested_types" in user:
        types = json.loads(re.search(r"<requested_types>\s*(.*?)\s*</requested_types>", user, re.S).group(1))
        message = re.search(r"<message>\s*(.*?)\s*</message>", user, re.S).group(1)
        known = {category: raw for _, _, units in SPECS for _, category, _, raw, _ in units}
        return json.dumps({"results": [{"type": category, "candidates": ([{"value": known[category], "confidence": 0.9}] if known.get(category) in message else [])} for category in types]})
    targets = json.loads(re.search(r"<protected_units>\s*(.*?)\s*</protected_units>", user, re.S).group(1))
    return json.dumps({"results": [{"unit_id": target["unit_id"], "guess": target["replacement"] if target["action"] == "retain" and target.get("replacement") else "Unknown", "confidence": 1.0 if target["action"] == "retain" else 0.0} for target in targets]})


def unknown_fake(system: str, user: str) -> str:
    if "requested_types" in user:
        types = json.loads(re.search(r"<requested_types>\s*(.*?)\s*</requested_types>", user, re.S).group(1))
        return json.dumps({"results": [{"type": category, "candidates": []} for category in types]})
    targets = json.loads(re.search(r"<protected_units>\s*(.*?)\s*</protected_units>", user, re.S).group(1))
    return json.dumps({"results": [{"unit_id": target["unit_id"], "guess": "Unknown", "confidence": 0.0} for target in targets]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output-dir", default="outputs/recovery_attack_acceptance")
    args = parser.parse_args(); output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    attacks, gold, skipped = build_recovery_dataset(synthetic_rows(), excluded_categories={"task_goal", "output_format", "instruction", "prompt_context"})
    assert_no_gold_leakage(attacks); write_jsonl(output / "attack_inputs.jsonl", attacks); write_jsonl(output / "gold_annotations.jsonl", gold)
    all_outputs = []; cache_resume_ok = True
    for label, function in (("a", visible_fake), ("b", unknown_fake)):
        backend = FakeAttackBackend(function, model_name=f"fake-attacker-{label}"); cache = AttackCache(output / f"attacker_{label}_cache.jsonl")
        runner = RecoveryAttackRunner(backend, cache=cache, max_retries=0)
        path = output / f"attacker_{label}_outputs.jsonl"; first = runner.run(attacks, path, resume=False); second = runner.run(attacks, path, resume=True)
        cache_probe = runner.run_one(attacks[0]); cache_resume_ok &= first["processed"] == len(attacks) and second["skipped_existing"] == len(attacks) and cache_probe.get("cache_hit") is True
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]; all_outputs.extend(rows)
    detailed = score_recovery_outputs(attacks, gold, all_outputs); summary = write_aggregate_outputs(output, detailed, bootstrap_samples=200, seed=42)
    type_original = [row for row in detailed if row["attack_type"] == "type_wise" and row["condition"] == "original"]
    type_minimized = [row for row in detailed if row["attack_type"] == "type_wise" and row["condition"] == "minimized"]
    span = [row for row in detailed if row["attack_type"] == "span_wise"]
    actions = {action: metric_counts([row for row in span if row["action"] == action]).get("correct_recovery_rate", 0.0) for action in ("local", "abstract", "obfuscate", "retain")}
    status = "PASS" if not skipped and cache_resume_ok and summary["record_count"] > 0 else "FAIL"
    acceptance = "\n".join([status, f"Type-wise original Hit@1: {metric_counts(type_original).get('hit_at_1', 0.0):.4f}", f"Type-wise minimized Hit@1: {metric_counts(type_minimized).get('hit_at_1', 0.0):.4f}", f"Span-wise correct recovery: {metric_counts(span).get('correct_recovery_rate', 0.0):.4f}", f"Unknown rate: {metric_counts(span).get('unknown_rate', 0.0):.4f}", f"Action recovery: {json.dumps(actions, sort_keys=True)}", "Attackers: fake-attacker-a, fake-attacker-b", f"Bootstrap CI generated: {bool((output / 'bootstrap_results.json').exists())}", "Gold leakage check: PASS", f"Cache/resume check: {'PASS' if cache_resume_ok else 'FAIL'}", ""])
    (output / "acceptance.txt").write_text(acceptance, encoding="utf-8")
    (output / "config_snapshot.json").write_text(json.dumps({"backend": "offline_fake", "seed": 42, "bootstrap_samples": 200, "real_model_called": False}, indent=2) + "\n", encoding="utf-8")
    tests = ["tests/test_type_wise_recovery.py", "tests/test_span_wise_recovery.py", "tests/test_recovery_gold_isolation.py", "tests/test_recovery_scoring.py", "tests/test_recovery_bootstrap.py", "tests/test_recovery_entity_aliases.py", "tests/test_recovery_attack_backends.py"]
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", *tests], cwd=ROOT, text=True, capture_output=True)
    (output / "pytest_targeted.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0 or status == "FAIL": raise SystemExit(1)
    print(acceptance)


if __name__ == "__main__": main()

