#!/usr/bin/env python3
"""Shapley-style dependency labels via leave-one-out + LLM plan similarity.

For each prompt:
  1. Parse IUs from the full prompt
  2. Generate a reference travel plan from the FULL prompt
  3. Remove each IU, regenerate plan, compute ROUGE-L similarity vs reference
  4. delta_i = 1 - similarity(prompt_without_IU_i, reference)
  5. Normalize: d_i = delta_i / sum(delta)

Uses local Qwen2.5-0.5B for plan generation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.schemas import Task  # noqa: E402


def load_llm(model_path: str, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading LLM from {model_path} on {device}...", file=sys.stderr, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    if device == "cuda":
        model = model.cuda()
    model.eval()
    print("LLM loaded.", file=sys.stderr, flush=True)
    return model, tokenizer


def generate_plan(model, tokenizer, prompt: str, max_tokens: int = 100, device: str = "cuda") -> str:
    import torch
    msgs = [{"role": "user", "content": f"Write a concise travel plan summary: {prompt}"}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def rouge_l_similarity(ref: str, hyp: str) -> float:
    """Simple ROUGE-L: longest common subsequence / avg length."""
    ref_words = ref.lower().split()
    hyp_words = hyp.lower().split()
    if not ref_words or not hyp_words:
        return 0.0
    m, n = len(ref_words), len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if ref_words[i] == hyp_words[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    precision = lcs / n if n > 0 else 0
    recall = lcs / m if m > 0 else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def judge_plan_quality(model, tokenizer, original_prompt: str, plan: str, device: str) -> float:
    """Use the LLM itself as a judge: rate the plan 0-10."""
    judge_prompt = (
        f"You are a travel plan evaluator. Rate how well this travel plan addresses "
        f"ALL constraints in the user's original request.\n\n"
        f"Original request:\n{original_prompt}\n\n"
        f"Travel plan:\n{plan}\n\n"
        f"Consider: destination, dates, budget, hotel requirements, number of people, "
        f"companions, health conditions, accessibility needs. "
        f"Rate on a scale of 0-10 where 10 = perfectly addresses all constraints. "
        f"Output ONLY a single number (0-10). No explanation."
    )
    msgs = [{"role": "user", "content": judge_prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}
    import torch
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=10, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    import re
    numbers = re.findall(r"\d+\.?\d*", response)
    if numbers:
        return min(10.0, max(0.0, float(numbers[0])))
    return 5.0


def build_ablated_prompt(original: str, start: int | None, end: int | None) -> str:
    if start is not None and end is not None and start >= 0 and end > start:
        return original[:start] + " " + original[end:]
    return original


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-prompts", type=int, default=10)
    p.add_argument("--output", default="data/shapley_train.jsonl")
    p.add_argument("--device", default="cpu")
    p.add_argument("--model-path", default=None)
    p.add_argument("--judge", action="store_true",
                   help="Use LLM as judge (0-10 score) instead of ROUGE similarity")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import random
    random.seed(args.seed)

    # Load prompts (prefer shorter ones for 0.5B model)
    with open("data/travel_privacy_prompts.txt", encoding="utf-8") as f:
        all_prompts = [p.strip() for p in f.read().split("\n\n") if p.strip()]

    # Sort by length, take from the shorter half for better LLM response
    all_prompts.sort(key=len)
    pool = all_prompts[:len(all_prompts) // 2]  # shorter prompts work better with 0.5B
    prompts = random.sample(pool, min(args.num_prompts, len(pool)))

    # LLM
    if args.model_path:
        model_path = args.model_path
    else:
        cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
        snaps = list(cache.glob("snapshots/*"))
        model_path = str(snaps[0]) if snaps else "Qwen/Qwen2.5-0.5B-Instruct"
    model, tokenizer = load_llm(model_path, args.device)

    parser = RuleInformationParser()
    task_obj = Task("shapley", "travel_planning", "help plan")
    records = []

    for idx, prompt in enumerate(prompts):
        print(f"\n[{idx+1}/{len(prompts)}] {prompt[:100]}...", file=sys.stderr, flush=True)

        units = parser.parse(prompt, task_obj)
        if len(units) < 3:
            continue

        # Reference: plan from FULL prompt + its score
        ref_plan = generate_plan(model, tokenizer, prompt, max_tokens=150, device=args.device)
        if args.judge:
            full_score = judge_plan_quality(model, tokenizer, prompt, ref_plan, args.device)
            print(f"  Ref plan score: {full_score:.1f}/10", file=sys.stderr, flush=True)
        else:
            print(f"  Ref plan: {ref_plan[:120]}...", file=sys.stderr, flush=True)

        # Leave-one-out
        iu_list = []
        deltas = {}
        for unit in units:
            ablated = build_ablated_prompt(prompt, unit.start, unit.end)
            if not ablated.strip() or ablated == prompt:
                continue

            hyp_plan = generate_plan(model, tokenizer, ablated, max_tokens=150, device=args.device)

            if args.judge:
                # LLM-as-Judge: score the ablated plan
                ablated_score = judge_plan_quality(model, tokenizer, prompt, hyp_plan, args.device)
                delta = round(max(0.0, full_score - ablated_score) / 10.0, 4)  # normalize to [0,1]
                print(f"    -{unit.category}: {unit.text[:25]:<26} score={ablated_score:.1f} delta={delta:.3f}", file=sys.stderr, flush=True)
            else:
                # ROUGE-L similarity vs reference
                sim = rouge_l_similarity(ref_plan, hyp_plan)
                delta = round(1.0 - sim, 4)
                print(f"    -{unit.category}: {unit.text[:25]:<26} sim={sim:.2f} delta={delta:.3f}", file=sys.stderr, flush=True)

            deltas[unit.uid] = delta

            iu_list.append({"uid": unit.uid, "text": unit.text, "category": unit.category,
                          "span": [unit.start, unit.end]})
            print(f"    -{unit.category}: {unit.text[:25]:<26} sim={sim:.2f} delta={delta:.3f}", file=sys.stderr, flush=True)

        # Normalize
        total = sum(deltas.values()) or 1.0
        labels = [round(deltas.get(iu["uid"], 0.0) / total, 4) for iu in iu_list]

        records.append({"task": task_obj.to_dict(), "prompt": prompt,
                       "information_units": iu_list, "dependency_labels": labels})

        summary = ", ".join(f"{iu['category']}={d:.3f}" for iu, d in zip(iu_list, labels))
        print(f"  Shapley: {summary}", file=sys.stderr, flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nDone: {len(records)} -> {out_path}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
