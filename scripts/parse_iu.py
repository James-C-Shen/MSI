from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi import Task
from te_msi.parser.gliner_extractor import DEFAULT_GLINER_MODEL
from te_msi.parser.ner_llm_parser import DEFAULT_LOCAL_MODEL_PATH, NERLLMInformationParser, TransformersLLMClient
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_parser import RuleBasedTaskParser


def build_parser(args):
    if args.parser == "rule":
        return RuleInformationParser()
    enable_llm = args.enable_llm and not args.disable_llm and not args.skip_llm
    enable_gliner = args.enable_gliner and not args.disable_gliner
    llm_client = None
    if enable_llm:
        llm_client = TransformersLLMClient(
            model_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            device=args.llm_device,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            trust_remote_code=not args.no_trust_remote_code,
        )
    return NERLLMInformationParser(
        llm_client=llm_client,
        gliner_model_name=args.gliner_model_path,
        gliner_threshold=args.gliner_threshold,
        gliner_device=args.gliner_device,
        use_llm=enable_llm,
        use_few_shot=not args.no_few_shot,
        enable_gliner=enable_gliner,
        legal_llm_fallback=args.legal_llm_fallback,
        legal_window_before=args.legal_window_before,
        legal_window_after=args.legal_window_after,
        debug_llm=args.debug_llm,
    )


def parse_prompt(prompt: str, args, iu_parser) -> dict:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    started = time.perf_counter()
    task = RuleBasedTaskParser().parse(
        prompt=prompt,
        task_id=args.task_id,
        task_type=args.task_type,
        instruction=args.instruction,
        threshold=args.threshold,
    )
    if args.parser in {"fast", "template", "ner_llm"}:
        task, units = iu_parser.parse_with_task(prompt, task)
    else:
        units = iu_parser.parse(prompt, task)
    serialized_units = [_serialize_unit(unit, prompt) for unit in units]
    payload = {
        "task": task.to_dict(),
        "information_units": serialized_units,
        "summary": {
            "prompt_characters": len(prompt),
            "information_unit_count": len(serialized_units),
            "spanned_unit_count": sum(unit["span"] is not None for unit in serialized_units),
            "span_match_count": sum(unit["span_matches_raw"] is True for unit in serialized_units),
            "span_mismatch_count": sum(unit["span_matches_raw"] is False for unit in serialized_units),
            "category_counts": _counts(unit["semantic_category"] for unit in serialized_units),
            "source_counts": _counts(
                source
                for unit in serialized_units
                for source in unit.get("source", [])
            ),
        },
    }
    payload["timing"] = {
        "parse_seconds": round(time.perf_counter() - started, 4),
    }
    return payload


def _counts(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _serialize_unit(unit, prompt: str) -> dict[str, Any]:
    payload = unit.to_dict()
    span = payload.get("span")
    span_text = None
    span_matches_raw = None
    if isinstance(span, list) and len(span) == 2:
        start, end = int(span[0]), int(span[1])
        if 0 <= start <= end <= len(prompt):
            span_text = prompt[start:end]
            span_matches_raw = span_text == str(payload.get("raw_content") or "")
        else:
            span_matches_raw = False
    payload.update(
        {
            "span_text": span_text,
            "span_matches_raw": span_matches_raw,
            "rarity": float(unit.rarity),
            "abstract_text": unit.abstract_text,
            "obfuscated_text": unit.obfuscated_text,
            "processing_utility": dict(unit.processing_utility),
            "metadata": dict(unit.metadata),
        }
    )
    return payload


def _write_payload(payload: dict[str, Any], output: Path | None, *, compact: bool) -> None:
    rendered = json.dumps(
        payload,
        ensure_ascii=False,
        indent=None if compact else 2,
    ) + "\n"
    if output is None:
        print(rendered, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    print(f"Wrote IU parser result to {output}", file=sys.stderr)


def run_interactive(args) -> None:
    iu_parser = build_parser(args)
    should_preload = (args.enable_gliner and not args.disable_gliner) or (args.enable_llm and not args.disable_llm and not args.skip_llm)
    if should_preload and hasattr(iu_parser, "preload"):
        print("Loading TE-MSI parser models...", file=sys.stderr, flush=True)
        preload_started = time.perf_counter()
        iu_parser.preload()
        print(f"Loaded TE-MSI parser models in {time.perf_counter() - preload_started:.2f}s.", file=sys.stderr, flush=True)
    print("TE-MSI IU parser is ready. Enter a prompt, or type 'exit'/'quit' to stop.", file=sys.stderr)
    for line in sys.stdin:
        prompt = line.strip()
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", ":q"}:
            break
        payload = parse_prompt(prompt, args, iu_parser)
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a prompt into TE-MSI Information Units.")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", help="Prompt text. If omitted, read from stdin.")
    prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 text file containing the prompt.")
    parser.add_argument("--task-type", help="Optional override. If omitted, infer from prompt.")
    parser.add_argument("--task-id", default="iu_parse_demo")
    parser.add_argument("--instruction", help="Optional override. If omitted, infer from prompt.")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--parser", choices=["fast", "template", "rule", "ner_llm"], default="fast")
    parser.add_argument("--model-path", default=DEFAULT_LOCAL_MODEL_PATH)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--llm-max-new-tokens", dest="max_new_tokens", type=int, help="Alias for --max-new-tokens.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--llm-device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--no-trust-remote-code", action="store_true")
    parser.add_argument("--gliner-model-path", default=DEFAULT_GLINER_MODEL)
    parser.add_argument("--gliner-threshold", type=float, default=0.45)
    parser.add_argument("--gliner-device", default="auto")
    parser.add_argument("--enable-gliner", action="store_true", help="Enable optional GLiNER span extraction.")
    parser.add_argument("--disable-gliner", action="store_true", help="Disable optional GLiNER span extraction.")
    parser.add_argument("--enable-llm", action="store_true", help="Enable optional local Llama semantic fallback.")
    parser.add_argument("--disable-llm", action="store_true", help="Disable optional local Llama semantic fallback.")
    parser.add_argument("--legal-llm-fallback", action="store_true", help="Use Llama for low-confidence CaseHOLD sentence classification when --enable-llm is set.")
    parser.add_argument("--legal-window-before", type=int, default=8)
    parser.add_argument("--legal-window-after", type=int, default=3)
    parser.add_argument("--debug-llm", action="store_true", help="Print legal LLM prompt, raw output, JSON parse errors, and merge counts.")
    parser.add_argument("--skip-llm", action="store_true", help="Use GLiNER/rule candidates only without loading the local LLM.")
    parser.add_argument("--no-few-shot", action="store_true", help="Disable few-shot examples in the LLM IU parsing prompt.")
    parser.add_argument("--interactive", action="store_true", help="Keep models loaded and parse prompts from stdin until exit.")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    parser.add_argument("--compact", action="store_true", help="Write compact single-line JSON.")
    args = parser.parse_args()

    if args.interactive:
        if args.prompt is not None or args.prompt_file is not None or args.output is not None:
            parser.error("--interactive cannot be combined with --prompt, --prompt-file, or --output")
        run_interactive(args)
        return

    if args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    else:
        prompt = args.prompt if args.prompt is not None else sys.stdin.read().strip()
    iu_parser = build_parser(args)
    payload = parse_prompt(prompt, args, iu_parser)
    _write_payload(payload, args.output, compact=args.compact)


if __name__ == "__main__":
    main()
