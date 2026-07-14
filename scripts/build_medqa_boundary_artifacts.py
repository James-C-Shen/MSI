#!/usr/bin/env python3
"""Build compact Boundary v1 artifacts from the canonical policy JSONL."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.parser.evaluation import evaluate_parser_quality
from te_msi.pipeline.request_emission import validate_request_emission_consistency


OPTIMIZED_V3_BASELINE = {
    "overlap_pairs": 102,
    "visible_transformed_value_missing": 232,
    "retain_transmission_warnings": 73,
    "local_raw_exposure": 46,
    "exact_boundary_recall": 0.4844533600802407,
    "exact_category_recall": 0.1945837512537613,
    "mention_count": 1476,
}


def _shift(units: list[dict], offset: int) -> list[dict]:
    output = []
    for unit in units:
        span = unit.get("span")
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            continue
        output.append({**unit, "span": [int(span[0]) + offset, int(span[1]) + offset]})
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--skip-manifest", action="store_true", help="Do not regenerate the large expanded manifest JSONL")
    parser.add_argument("--coarse-category-map", help="Optional evaluation-only fine-to-coarse category map")
    args = parser.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
    retain_rows = {str(row["sample_id"]): row for row in rows if row.get("policy_name") == "all_retain"}
    gold_rows = {str(row["sample_id"]): row for row in (json.loads(line) for line in Path(args.gold).read_text(encoding="utf-8").splitlines() if line.strip())}
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    coarse_category_mapping = (
        json.loads(Path(args.coarse_category_map).read_text(encoding="utf-8"))
        if args.coarse_category_map else None
    )

    status_counts, reason_counts = Counter(), Counter()
    manifest_handle = None if args.skip_manifest else (output / "request_emission_manifest.jsonl").open("w", encoding="utf-8")
    try:
        for row in rows:
            for record in row.get("request_emission_manifest", []):
                status_counts[str(record.get("emission_status"))] += 1
                reason_counts[str(record.get("emission_reason"))] += 1
                if manifest_handle is not None:
                    manifest_handle.write(json.dumps({"sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), **record}, ensure_ascii=False) + "\n")
    finally:
        if manifest_handle is not None:
            manifest_handle.close()
    consistency = Counter()
    for row in rows:
        current_consistency = validate_request_emission_consistency(
            row.get("allocation_policy", {}),
            str(row.get("minimal_cloud_request", "")),
            row.get("request_emission_manifest", []),
        )
        for key, value in current_consistency.get("summary", {}).items():
            consistency[key] += int(value)
    (output / "request_emission_summary.json").write_text(json.dumps({
        "policy_rows": len(rows), "status_counts": dict(status_counts), "reason_counts": dict(reason_counts),
        "consistency": dict(consistency),
        "all_rows_valid": all(
            validate_request_emission_consistency(
                row.get("allocation_policy", {}),
                str(row.get("minimal_cloud_request", "")),
                row.get("request_emission_manifest", []),
            )["valid"]
            for row in rows
        ),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pair_counts, component_kinds = Counter(), Counter()
    for row in retain_rows.values():
        overlap = row.get("overlap_resolution", {})
        pair_counts.update(overlap.get("pair_counts", {}))
        for component in overlap.get("components", []):
            component_kinds.update(component.get("kinds", []))
    (output / "overlap_resolution_summary.json").write_text(json.dumps({
        "sample_count": len(retain_rows), "pair_counts": dict(pair_counts),
        "overlap_pair_count": sum(pair_counts.values()), "component_kind_counts": dict(component_kinds),
        "unresolved_crossing_overlap": consistency.get("unresolved_crossing_overlap_omissions", 0),
    }, indent=2) + "\n", encoding="utf-8")

    def metrics(ids: set[str], category_mapping: dict[str, str] | None = None) -> dict:
        gold, predicted = [], []
        prediction_sources = Counter()
        for index, sample_id in enumerate(sorted(ids)):
            if sample_id not in retain_rows or sample_id not in gold_rows:
                continue
            offset = index * 1_000_000
            expected = [unit for unit in gold_rows[sample_id].get("information_units", []) if (unit.get("metadata") or {}).get("baseline_entity")]
            gold.extend(_shift(expected, offset))
            predicted_units = retain_rows[sample_id].get("parser_information_units")
            if predicted_units is None:
                # Boundary v1 runs created before the benchmark writer exposed the
                # parser field still retain the boundary-resolved IU set here.
                predicted_units = retain_rows[sample_id].get("allocation_policy", {}).get("allocated_units", [])
                prediction_sources["boundary_resolved_allocated_units_fallback"] += 1
            else:
                prediction_sources["pre_policy_parser_information_units"] += 1
            predicted.extend(_shift(predicted_units, offset))
        result = evaluate_parser_quality(
            gold,
            predicted,
            iou_threshold=args.iou_threshold,
            category_mapping=category_mapping,
        )
        result["evaluation_input"] = {
            "gold_source": "normalized_information_units_with_baseline_entity_metadata",
            "prediction_sources": dict(prediction_sources),
            "raw_gliner_candidates": False,
            "ontology_aligned_human_gold": False,
        }
        return result

    all_ids = set(retain_rows)
    parser_metrics = {
        "overall": metrics(all_ids),
        "calibration": metrics(set(split["calibration"])),
        "heldout": metrics(set(split["heldout"])),
        "split_metadata": {key: split[key] for key in ("seed", "calibration_ratio", "split_method", "dataset_sha256", "sample_count")},
        "threshold_config_applied": False,
    }
    (output / "parser_metrics.json").write_text(json.dumps(parser_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if coarse_category_mapping:
        coarse_metrics = {
            "overall": metrics(all_ids, coarse_category_mapping),
            "calibration": metrics(set(split["calibration"]), coarse_category_mapping),
            "heldout": metrics(set(split["heldout"]), coarse_category_mapping),
            "split_metadata": parser_metrics["split_metadata"],
            "category_map_path": args.coarse_category_map,
            "threshold_config_applied": False,
        }
        (output / "parser_metrics_coarse.json").write_text(
            json.dumps(coarse_metrics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        comparison_lines = [
            "# Fine vs coarse parser ontology diagnostics",
            "",
            "The coarse view is evaluation-only and does not change parser output or canonical categories.",
            "The baseline gold is not ontology-aligned human annotation, so this table diagnoses ontology mismatch rather than establishing final parser quality.",
            "",
            "| Split | View | Exact conditional category accuracy | IoU conditional category accuracy | Joint IoU F1 | Privacy-weighted recall |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for split_name in ("overall", "calibration", "heldout"):
            for view_name, values in (("fine", parser_metrics[split_name]), ("coarse", coarse_metrics[split_name])):
                comparison_lines.append(
                    f"| {split_name} | {view_name} | "
                    f"{values['category']['accuracy_given_exact_span']:.4f} | "
                    f"{values['category']['accuracy_given_iou_match']:.4f} | "
                    f"{values['joint']['iou_and_category']['f1']:.4f} | "
                    f"{values['privacy_weighted_recall']:.4f} |"
                )
        (output / "parser_ontology_comparison.md").write_text(
            "\n".join(comparison_lines) + "\n",
            encoding="utf-8",
        )
    overall = parser_metrics["overall"]
    lines = [
        "# Parser metrics v2", "", f"Samples: {len(all_ids)}", "",
        "| Metric | Precision | Recall | F1 |", "|---|---:|---:|---:|",
    ]
    for label, value in overall["span"].items():
        lines.append(f"| Span {label} | {value['precision']:.4f} | {value['recall']:.4f} | {value['f1']:.4f} |")
    lines.extend(["", f"- Exact-span category accuracy: {overall['category']['accuracy_given_exact_span']:.4f}", f"- IoU category accuracy: {overall['category']['accuracy_given_iou_match']:.4f}", f"- Privacy-weighted recall: {overall['privacy_weighted_recall']:.4f}", "", "Calibration and held-out metrics are separated in `parser_metrics.json`."])
    (output / "parser_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    entity_count = sum(len(row.get("fast_tie", {}).get("entity_exposures", [])) for row in rows)
    mention_count = sum(len(row.get("fast_tie", {}).get("unit_exposures", [])) for row in rows)
    local_counts = Counter(cause.get("leak_class") for row in rows for cause in row.get("local_exposure_causes", []))
    comparison = {
        "optimized_v3_baseline": OPTIMIZED_V3_BASELINE,
        "boundary_consistent_v1": {
            "overlap_pairs": sum(pair_counts.values()),
            "unresolved_crossing_overlap": consistency.get("unresolved_crossing_overlap_omissions", 0),
            "unexplained_visible_omissions": consistency.get("unexplained_visible_omissions", 0),
            "unexplained_retain_omissions": consistency.get("unexplained_retain_omissions", 0),
            "request_builder_errors": consistency.get("request_builder_errors", 0),
            "local_exposure_classes": dict(local_counts),
            "mention_count_policy_evaluations": mention_count,
            "entity_count_policy_evaluations": entity_count,
            "repeated_mention_count": mention_count - entity_count,
        },
        "baseline_source": "User-provided optimized_v3 acceptance record; optimized_v3 output directory was previously deleted with user approval to free disk.",
    }
    (output / "optimized_v3_comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
