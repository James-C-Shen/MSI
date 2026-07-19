#!/usr/bin/env python3
"""Build actual CaseHOLD LOO labels for the legal dependency model.

For each legal information unit, the script replaces that one span with a
fixed redaction token and scores the A--E holding options using a local causal
LM.  The target label is the non-negative decrease in the gold holding's
conditional probability.  The model is loaded once and remains resident on
the selected GPU for the whole labeling stage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.logprob_scorer import CandidateLogProbScorer
from te_msi.dependency.legal_holding_utility import (
    LABELS,
    loo_label,
    holding_selection_prompt,
    replace_unit_with_redaction,
    stable_partition,
    target_utility,
)
from te_msi.parser.legal_casehold_parser import LegalCaseHOLDTemplateParser
from te_msi.schemas import Task


SCHEMA_VERSION = "casehold_holding_loo_v1"


def _sample_id(record: dict[str, Any], line_number: int) -> str:
    value = record.get("index")
    return f"casehold_{value}" if value not in (None, "") else f"casehold_line_{line_number:05d}"


def _unit_dict(unit: Any) -> dict[str, Any]:
    return {
        "id": str(unit.uid),
        "raw_content": str(unit.raw_content),
        "span": [unit.start, unit.end],
        "semantic_category": str(unit.semantic_category),
        "role": unit.role,
        "metadata": dict(unit.metadata or {}),
    }


def _score(scorer: CandidateLogProbScorer, context: str, choices: list[str], target: str) -> tuple[float, int]:
    scores = scorer.score_candidates(
        holding_selection_prompt(context, choices),
        list(LABELS[: len(choices)]),
        target,
    )
    return target_utility(scores)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(item["sample_id"]) for item in _read_jsonl(path)}


def _invalid_casehold_reason(prompt: str, choices: list[str], gold_index: int | None) -> str | None:
    if not prompt:
        return "missing_prompt"
    if "<HOLDING>" not in prompt:
        return "missing_holding_marker"
    if not 2 <= len(choices) <= len(LABELS):
        return f"invalid_choice_count:{len(choices)}"
    if gold_index is None or not 0 <= gold_index < len(choices):
        return "invalid_zero_based_correct_choice"
    return None


def _write_split(records: list[dict[str, Any]], path: Path, partition: str) -> int:
    selected = [record for record in records if record["split"] == partition]
    with path.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate actual CaseHOLD holding-selection LOO labels")
    parser.add_argument("--input", required=True, help="Prefiltered CaseHOLD JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True, help="Local HF causal-LM path used as legal utility evaluator")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32", "auto"))
    parser.add_argument("--batch-size", type=int, default=5, help="Candidate letters per forward batch")
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--load-in-4bit", action="store_true", help="Load the holding-selection evaluator in 4-bit NF4")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / "casehold_loo_labels.jsonl"
    excluded_path = output_dir / "excluded_records.jsonl"
    if labels_path.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"{labels_path} exists; pass --resume or --overwrite")
    if args.overwrite and labels_path.exists():
        labels_path.unlink()
    if args.overwrite and excluded_path.exists():
        excluded_path.unlink()

    records = _read_jsonl(input_path)
    if args.max_samples is not None:
        records = records[: max(0, args.max_samples)]
    completed = _existing_ids(labels_path) if args.resume else set()
    excluded = _existing_ids(excluded_path) if args.resume else set()
    parser_impl = LegalCaseHOLDTemplateParser(legal_llm_fallback=False)
    scorer = CandidateLogProbScorer(
        model_path=args.model_path,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_prompt_length=args.max_prompt_length,
        max_candidate_tokens=2,
        scoring_mode="total_logprob",
        load_in_4bit=args.load_in_4bit,
    )
    scorer.load()
    print(f"[load] legal utility evaluator is resident on {args.device}; model_load_count={scorer.model_load_count}", flush=True)

    mode = "a" if args.resume and labels_path.exists() else "w"
    processed = skipped = skipped_invalid = 0
    excluded_mode = "a" if args.resume and excluded_path.exists() else "w"
    with labels_path.open(mode, encoding="utf-8") as output, excluded_path.open(excluded_mode, encoding="utf-8") as excluded_output:
        for line_number, record in enumerate(records, start=1):
            sample_id = _sample_id(record, line_number)
            if sample_id in completed:
                skipped += 1
                continue
            prompt = str(record.get("original_message") or record.get("user_message") or "").strip()
            choices = [str(value) for value in record.get("choices", []) if value is not None]
            try:
                gold_index: int | None = int(record.get("correct_choice"))
            except (TypeError, ValueError):
                gold_index = None
            invalid_reason = _invalid_casehold_reason(prompt, choices, gold_index)
            if invalid_reason is not None:
                if sample_id not in excluded:
                    excluded_output.write(json.dumps({
                        "sample_id": sample_id,
                        "source_line": line_number,
                        "reason": invalid_reason,
                    }, ensure_ascii=False) + "\n")
                    excluded_output.flush()
                skipped_invalid += 1
                print(f"[skip] {sample_id}: {invalid_reason}", flush=True)
                continue
            assert gold_index is not None

            parsed = parser_impl.parse(prompt, Task(sample_id, "legal_holding_selection", "Select the legal holding.", domain="legal"))
            if parsed is None:
                raise ValueError(f"{sample_id}: CaseHOLD parser did not find a holding marker")
            task, units = parsed
            target = LABELS[gold_index]
            full_utility, full_rank = _score(scorer, prompt, choices, target)
            labels: list[float] = []
            per_unit: list[dict[str, Any]] = []
            for unit in units:
                ablated = replace_unit_with_redaction(
                    prompt,
                    start=unit.start,
                    end=unit.end,
                    text=unit.raw_content,
                )
                ablated_utility, ablated_rank = _score(scorer, ablated, choices, target)
                audit = loo_label(full_utility, ablated_utility)
                labels.append(audit["dependency_label"])
                per_unit.append({
                    "unit_id": unit.uid,
                    "category": unit.semantic_category,
                    "role": unit.role,
                    "full_gold_rank": full_rank,
                    "ablated_gold_rank": ablated_rank,
                    **audit,
                })

            payload = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": sample_id,
                "split": stable_partition(sample_id, args.train_ratio),
                "task": {
                    "task_id": sample_id,
                    "task_type": task.task_type,
                    "instruction": task.instruction,
                    "domain": task.domain,
                    "metadata": {"dataset": "casehold", "label_method": SCHEMA_VERSION},
                },
                "prompt": prompt,
                "information_units": [_unit_dict(unit) for unit in units],
                "dependency_labels": labels,
                "label_metadata": {
                    "utility_definition": "gold_option_probability_under_local_holding_selector",
                    "ablation": "replace_one_legal_iu_with_fixed_redaction_token",
                    "teacher": {
                        "backend": "CandidateLogProbScorer",
                        "model_path": args.model_path,
                        "dtype": args.dtype,
                        "load_in_4bit": bool(args.load_in_4bit),
                        "scoring_mode": "total_logprob",
                        "candidate_format": "option_letters",
                    },
                    "gold_option": target,
                    "full_utility": full_utility,
                    "full_gold_rank": full_rank,
                    "per_unit": per_unit,
                },
            }
            output.write(json.dumps(payload, ensure_ascii=False) + "\n")
            output.flush()
            processed += 1
            print(f"[labels] {processed + skipped}/{len(records)} {sample_id}: {len(units)} IUs, gold_p={full_utility:.4f}, gold_rank={full_rank}", flush=True)

    all_labels = _read_jsonl(labels_path)
    excluded_records = _read_jsonl(excluded_path)
    train_count = _write_split(all_labels, output_dir / "train.jsonl", "train")
    val_count = _write_split(all_labels, output_dir / "validation.jsonl", "validation")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "input": str(input_path),
        "labels": str(labels_path),
        "records": len(all_labels),
        "source_records": len(records),
        "excluded_records": len(excluded_records),
        "processed_this_run": processed,
        "skipped_on_resume": skipped,
        "skipped_invalid_this_run": skipped_invalid,
        "train_records": train_count,
        "validation_records": val_count,
        "scorer": scorer.diagnostics(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
