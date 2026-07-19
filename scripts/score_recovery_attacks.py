#!/usr/bin/env python
"""Score one or more recovery attack output JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from te_msi.audit.aggregation import write_aggregate_outputs
from te_msi.audit.bootstrap import paired_bootstrap_difference
from te_msi.audit.io_utils import read_records
from te_msi.audit.scoring import score_recovery_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-input", required=True); parser.add_argument("--gold", required=True); parser.add_argument("--attack-output", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000); parser.add_argument("--bootstrap-seed", type=int, default=42); parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    attacks, _ = read_records(args.attack_input, strict=True); gold, _ = read_records(args.gold, strict=True); outputs, _ = read_records(args.attack_output, strict=True)
    detailed = score_recovery_outputs(attacks, gold, outputs)
    summary = write_aggregate_outputs(args.output_dir, detailed, bootstrap_samples=args.bootstrap_samples, seed=args.bootstrap_seed)
    type_rows = [row for row in detailed if row["attack_type"] == "type_wise"]
    warnings = []
    original = [row for row in type_rows if row["condition"] == "original"]; minimized = [row for row in type_rows if row["condition"] == "minimized"]
    original_rate = sum(row["hit_at_1"] for row in original) / len(original) if original else 0.0; minimized_rate = sum(row["hit_at_1"] for row in minimized) / len(minimized) if minimized else 0.0
    if original and original_rate < 0.5: warnings.append("original_hit_at_1_below_0.5")
    if minimized and minimized_rate > original_rate: warnings.append("minimized_hit_at_1_exceeds_original")
    hit1_metric = lambda rows: sum(bool(row.get("hit_at_1")) for row in rows) / len(rows) if rows else 0.0
    paired_drop = paired_bootstrap_difference(original, minimized, hit1_metric, n_bootstrap=args.bootstrap_samples, seed=args.bootstrap_seed)
    sanity = {"original_hit_at_1": original_rate, "minimized_hit_at_1": minimized_rate, "hit_at_1_drop": original_rate - minimized_rate, "paired_hit_at_1_drop_ci": paired_drop, "warnings": warnings}
    (Path(args.output_dir) / "sanity_checks.json").write_text(json.dumps(sanity, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"detailed_records": len(detailed), "sanity_checks": sanity, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
