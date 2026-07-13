#!/usr/bin/env python3
"""Audit or optionally rewrite semantic categories in JSON/JSONL data."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any, Iterable
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from te_msi.categories import normalize_information_unit_category  # noqa: E402


def _looks_like_unit(value: Any) -> bool:
    return isinstance(value, dict) and any(key in value for key in ("semantic_category", "category", "label")) and any(
        key in value for key in ("raw_content", "text", "content", "id", "uid", "unit_id")
    )


def _iter_unit_containers(value: Any) -> Iterable[tuple[list[Any], int]]:
    if isinstance(value, list):
        if value and all(_looks_like_unit(item) for item in value):
            for index in range(len(value)):
                yield value, index
            return
        for item in value:
            yield from _iter_unit_containers(item)
    elif isinstance(value, dict):
        for key, child in value.items():
            if key in {"information_units", "allocated_units", "visible_information_units"} and isinstance(child, list):
                for index, item in enumerate(child):
                    if _looks_like_unit(item):
                        yield child, index
            elif isinstance(child, (dict, list)):
                yield from _iter_unit_containers(child)


def _read_input(path: Path) -> tuple[list[Any], bool]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()], True
    return [json.loads(text)], False


def _write_output(path: Path, roots: list[Any], jsonl: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in roots), encoding="utf-8")
    else:
        path.write_text(json.dumps(roots[0], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _task_context(root: Any) -> tuple[str | None, str | None]:
    if not isinstance(root, dict):
        return None, None
    task = root.get("task")
    if not isinstance(task, dict):
        observation = root.get("cloud_observation")
        task = observation.get("task") if isinstance(observation, dict) else None
    if not isinstance(task, dict):
        return None, None
    return task.get("domain"), task.get("task_type")


def audit_payloads(roots: list[Any], show_examples: int = 20) -> tuple[dict[str, Any], list[Any]]:
    normalized_roots = copy.deepcopy(roots)
    original_counts: dict[str, int] = {}
    canonical_counts: dict[str, int] = {}
    alias_count = 0
    unknown_examples: list[dict[str, Any]] = []
    total = 0
    unknown = 0
    for root_index, root in enumerate(normalized_roots):
        domain, task_type = _task_context(root)
        containers = (
            [(normalized_roots, root_index)]
            if _looks_like_unit(root)
            else _iter_unit_containers(root)
        )
        for container, index in containers:
            unit = container[index]
            raw_category = unit.get("semantic_category", unit.get("category", unit.get("label")))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                normalized = normalize_information_unit_category(
                    unit,
                    domain=domain,
                    task_type=task_type,
                    copy_unit=True,
                )
            container[index] = normalized
            record = normalized["metadata"]["category_normalization"]
            canonical = record["canonical"]
            original_key = str(record["original"])
            original_counts[original_key] = original_counts.get(original_key, 0) + 1
            canonical_counts[canonical] = canonical_counts.get(canonical, 0) + 1
            total += 1
            alias_count += int(record["alias_applied"])
            if record["unknown"]:
                unknown += 1
                if len(unknown_examples) < show_examples:
                    unknown_examples.append(
                        {
                            "unit_id": str(unit.get("id", unit.get("uid", unit.get("unit_id", "")))),
                            "raw_category": raw_category,
                            "normalized_token": record["normalized_token"],
                            "raw_content_excerpt": str(unit.get("raw_content", unit.get("text", unit.get("content", ""))))[:120],
                        }
                    )
    report = {
        "total_units": total,
        "canonical_count": total - unknown,
        "alias_applied_count": alias_count,
        "unknown_count": unknown,
        "unknown_rate": unknown / total if total else 0.0,
        "original_category_counts": dict(sorted(original_counts.items())),
        "canonical_category_counts": dict(sorted(canonical_counts.items())),
        "unknown_examples": unknown_examples,
    }
    return report, normalized_roots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--max-unknown-rate", type=float, default=0.01)
    parser.add_argument("--show-examples", type=int, default=20)
    parser.add_argument("--write-normalized", type=Path)
    args = parser.parse_args()
    if not 0.0 <= args.max_unknown_rate <= 1.0:
        parser.error("--max-unknown-rate must be between 0 and 1")
    if args.show_examples < 0:
        parser.error("--show-examples must be non-negative")

    roots, is_jsonl = _read_input(args.input)
    report, normalized_roots = audit_payloads(roots, show_examples=args.show_examples)
    if args.strict and report["unknown_count"]:
        report["status"] = "fail"
    elif report["unknown_rate"] > args.max_unknown_rate:
        report["status"] = "warn"
    else:
        report["status"] = "pass"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.write_normalized is not None:
        _write_output(args.write_normalized, normalized_roots, is_jsonl)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
