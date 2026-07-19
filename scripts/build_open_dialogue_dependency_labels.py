#!/usr/bin/env python3
"""Build privacy-safe GPT-4o LOO labels for ShareGPT and WildChat.

The local generator sees the original prompt.  Before any external judge call,
the prompt and both responses are deterministically redacted using the source
dataset's PII annotations.  GPT-4o therefore receives no raw annotated PII.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, re, sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from te_msi.config.env import load_project_env
from te_msi.dependency.legal_holding_utility import stable_partition
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge
from te_msi.utility.cache import JSONLCache

SCHEMA_VERSION = "open_dialogue_gpt4o_loo_safe_v1"
REDACTION = "[REDACTED CONTEXT]"
SYSTEM = "Answer the user's request helpfully and accurately. Follow all explicit constraints."


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _dataset_id(record: dict[str, Any], dataset: str, line: int) -> str:
    value = record.get("conversation_id") or record.get("conversation_hash") or record.get("index")
    return f"{dataset}_{value}" if value not in {None, ""} else f"{dataset}_line_{line:05d}"


def _prompt(record: dict[str, Any]) -> str:
    return str(record.get("original_message") or record.get("user_message") or "").strip()


def _pii_values(record: dict[str, Any]) -> list[tuple[str, str]]:
    pii = record.get("pii_dict") if isinstance(record.get("pii_dict"), dict) else {}
    variants = record.get("variants_map") if isinstance(record.get("variants_map"), dict) else {}
    result: list[tuple[str, str]] = []
    for index, (key, category) in enumerate(pii.items(), start=1):
        replacement = f"[PRIVATE_{index}]"
        values = [str(key)] + [str(v) for v in variants.get(key, []) if v]
        for value in values:
            if value.strip(): result.append((value, replacement))
    return sorted(result, key=lambda x: len(x[0]), reverse=True)


def safe_redact(text: str, replacements: list[tuple[str, str]]) -> str:
    value = str(text or "")
    for source, target in replacements:
        value = re.sub(re.escape(source), target, value, flags=re.IGNORECASE)
    return value


def _entity_units(prompt: str, record: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    pii = record.get("pii_dict") if isinstance(record.get("pii_dict"), dict) else {}
    variants = record.get("variants_map") if isinstance(record.get("variants_map"), dict) else {}
    spans: list[tuple[int, int, str, str]] = []
    for key, category in pii.items():
        for value in [str(key)] + [str(v) for v in variants.get(key, []) if v]:
            for match in re.finditer(re.escape(value), prompt, flags=re.IGNORECASE):
                spans.append((match.start(), match.end(), match.group(0), str(category).lower()))
    chosen: list[tuple[int, int, str, str]] = []
    for item in sorted(spans, key=lambda x: (x[0], -(x[1]-x[0]))):
        if any(not (item[1] <= old[0] or item[0] >= old[1]) for old in chosen): continue
        chosen.append(item)
        if len(chosen) >= limit: break
    return [{"id": f"E{i+1}", "raw_content": text, "span": [start,end], "semantic_category": "person_name" if category == "name" else "organization" if category in {"affiliation","organization"} else "private_entity", "role": "private_entity", "metadata": {"source": "prefiltered_pii", "source_category": category}} for i,(start,end,text,category) in enumerate(chosen)]


def _context_units(prompt: str, limit: int) -> list[dict[str, Any]]:
    pieces = [m for m in re.finditer(r"[^\n.!?]+[\n.!?]*", prompt) if m.group(0).strip()]
    if not pieces: pieces = [re.match(r"[\s\S]*", prompt)]
    group = max(1, math.ceil(len(pieces) / max(1, limit)))
    units: list[dict[str, Any]] = []
    for index in range(0, len(pieces), group):
        block = pieces[index:index+group]
        start, end = block[0].start(), block[-1].end()
        text = prompt[start:end]
        if text.strip():
            units.append({"id": f"C{len(units)+1}", "raw_content": text, "span": [start,end], "semantic_category": "task_goal" if not units else "prompt_context", "role": "task_goal" if not units else "factual_context", "metadata": {"source": "deterministic_open_context"}})
    return units[:limit]


def _ablate(prompt: str, unit: dict[str, Any]) -> str:
    start, end = unit["span"]
    if prompt[start:end] == unit["raw_content"]: return prompt[:start] + REDACTION + prompt[end:]
    pos = prompt.find(unit["raw_content"])
    if pos < 0: raise ValueError(f"Cannot locate IU {unit['id']}")
    return prompt[:pos] + REDACTION + prompt[pos + len(unit["raw_content"]):]


def _existing(path: Path) -> set[str]:
    return {str(row["sample_id"]) for row in _read(path)} if path.exists() else set()


def main() -> int:
    p=argparse.ArgumentParser(description="Generate safe GPT-4o LOO labels for open dialogue")
    p.add_argument("--sharegpt-input", required=True); p.add_argument("--wildchat-input", required=True); p.add_argument("--output-dir", required=True)
    p.add_argument("--samples-per-dataset", type=int, default=50); p.add_argument("--generator-model", default="/home/shenchenxi/models/Qwen2.5-7B-Instruct")
    p.add_argument("--device", default="cuda"); p.add_argument("--dtype", default="bf16"); p.add_argument("--load-in-4bit", action="store_true"); p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--judge-model", default="gpt-4o"); p.add_argument("--max-judge-calls", type=int, default=1400); p.add_argument("--max-context-units", type=int, default=6); p.add_argument("--max-entity-units", type=int, default=8)
    p.add_argument("--resume", action="store_true"); args=p.parse_args(); load_project_env()
    key=os.getenv("OPENAI_API_KEY", "")
    if not key: raise SystemExit("OPENAI_API_KEY is required; configure it in .env or the shell environment")
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True); labels=out/"open_dialogue_loo_labels.jsonl"; excluded=out/"excluded_records.jsonl"
    if labels.exists() and not args.resume: raise FileExistsError(f"{labels} exists; use --resume")
    completed=_existing(labels) if args.resume else set(); excluded_ids=_existing(excluded) if args.resume else set()
    generator=HFChatModelClient(args.generator_model, device=args.device, torch_dtype=args.dtype, max_new_tokens=args.max_new_tokens, load_in_4bit=args.load_in_4bit)
    generator.preload(); print(f"[load] Qwen resident; loads={generator.model_load_count}", flush=True)
    cache=JSONLCache(out/"gpt4o_safe_judge_cache.jsonl"); judge=OperationalizeOpenUtilityJudge(key, model=args.judge_model, cache=cache)
    sources=[("sharegpt",Path(args.sharegpt_input)),("wildchat",Path(args.wildchat_input))]; processed=0
    with labels.open("a" if args.resume else "w",encoding="utf-8") as handle, excluded.open("a" if args.resume else "w",encoding="utf-8") as bad:
      for dataset,path in sources:
       rows=_read(path)[:args.samples_per_dataset]
       for line,record in enumerate(rows,1):
        sample_id=_dataset_id(record,dataset,line)
        if sample_id in completed: continue
        prompt=_prompt(record)
        if not prompt:
          if sample_id not in excluded_ids: bad.write(json.dumps({"sample_id":sample_id,"reason":"missing_prompt"})+"\n")
          continue
        units=_context_units(prompt,args.max_context_units)+_entity_units(prompt,record,args.max_entity_units)
        if not units:
          if sample_id not in excluded_ids: bad.write(json.dumps({"sample_id":sample_id,"reason":"no_units"})+"\n")
          continue
        full=generator.generate(prompt,SYSTEM); replacements=_pii_values(record); safe_prompt=safe_redact(prompt,replacements); safe_full=safe_redact(full,replacements)
        scores=[]; audits=[]
        for unit in units:
          if judge.api_calls >= args.max_judge_calls: raise RuntimeError(f"max_judge_calls reached ({args.max_judge_calls}); resume after raising the cap")
          answer=generator.generate(_ablate(prompt,unit),SYSTEM); evaluation=judge.judge(safe_prompt,safe_full,safe_redact(answer,replacements))
          value=max(0.0,min(1.0,1.0-float(evaluation["utility"]))); scores.append(value)
          audits.append({"unit_id":unit["id"],"judge_utility":evaluation["utility"],"dependency_label":value,"judge":evaluation})
        task={"task_id":sample_id,"task_type":"open_ended_chat","instruction":"Answer the user request while respecting its constraints.","domain":"open_dialogue","metadata":{"dataset":dataset,"label_method":SCHEMA_VERSION}}
        handle.write(json.dumps({"schema_version":SCHEMA_VERSION,"sample_id":sample_id,"split":stable_partition(sample_id),"task":task,"prompt":prompt,"information_units":units,"dependency_labels":scores,"label_metadata":{"judge_model":args.judge_model,"judge_input_mode":"annotated_pii_redacted","full_response_sha256":hashlib.sha256(full.encode()).hexdigest(),"per_unit":audits}},ensure_ascii=False)+"\n"); handle.flush(); processed+=1
        print(f"[labels] {dataset} {sample_id}: {len(units)} IUs, api_calls={judge.api_calls}, cache={cache.diagnostics()['hits']}",flush=True)
    rows=_read(labels); train=[r for r in rows if r["split"]=="train"]; val=[r for r in rows if r["split"]=="validation"]
    for name,items in (("train.jsonl",train),("validation.jsonl",val)):
      (out/name).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in items),encoding="utf-8")
    manifest={"schema_version":SCHEMA_VERSION,"records":len(rows),"train_records":len(train),"validation_records":len(val),"processed_this_run":processed,"judge":judge.diagnostics(),"cache":cache.diagnostics(),"samples_per_dataset":args.samples_per_dataset,"max_judge_calls":args.max_judge_calls}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(manifest,ensure_ascii=False,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
