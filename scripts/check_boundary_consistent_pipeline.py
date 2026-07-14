#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.boundary_consistency import check_boundary_consistent_pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--parser-audit")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
    parser_audit = json.loads(Path(args.parser_audit).read_text(encoding="utf-8")) if args.parser_audit else None
    report = check_boundary_consistent_pipeline(rows, parser_audit)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        lines = ["# Boundary-Consistent IU Pipeline v1", "", f"Status: **{report['status']}**", "", f"Hard failures: {report['hard_failure_count']}", "", "## Summary", ""]
        lines.extend(f"- {key}: {value}" for key, value in sorted(report["summary"].items()))
        Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if args.strict and not report["valid"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
