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
import copy
import json
import re
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.schemas import Task  # noqa: E402


IDENTIFIER_CATEGORIES = {"person_name", "phone", "id_doc", "address", "name"}

TRAVEL_CATEGORY_PRIORS = {
    "route_origin": 0.90,
    "route_destination": 0.95,
    "destination": 0.95,
    "city": 0.75,
    "travel_date": 0.95,
    "trip_duration": 0.90,
    "budget": 0.90,
    "health_cond": 0.90,
    "accessibility_need": 0.85,
    "companions": 0.75,
    "travelling_with_baby": 0.80,
    "hotel_stars": 0.70,
    "stars": 0.70,
    "hotel_feature": 0.65,
    "feature": 0.65,
    "hotel_location_constraint": 0.70,
    "restaurant_food": 0.65,
    "attraction_preference": 0.60,
    "departure_time": 0.70,
    "transport_need": 0.70,
    "task_goal": 0.50,
    "health_negation": 0.25,
    "person_name": 0.03,
    "phone": 0.02,
    "id_doc": 0.02,
    "address": 0.03,
}

CATEGORY_TO_SLOTS = {
    "route_origin": ("origin",),
    "route_destination": ("destination",),
    "destination": ("destination",),
    "city": ("destination", "hotel_location"),
    "travel_date": ("date",),
    "trip_duration": ("duration",),
    "budget": ("budget",),
    "health_cond": ("health_constraint",),
    "health_negation": ("health_constraint",),
    "accessibility_need": ("accessibility",),
    "companions": ("companions",),
    "travelling_with_baby": ("companions", "health_constraint"),
    "hotel_stars": ("hotel_requirement",),
    "stars": ("hotel_requirement",),
    "hotel_feature": ("hotel_requirement",),
    "feature": ("hotel_requirement",),
    "hotel_location_constraint": ("hotel_location", "hotel_requirement"),
    "restaurant_food": ("restaurant_requirement",),
    "attraction_preference": ("attraction_requirement",),
    "departure_time": ("time",),
    "transport_need": ("transport_requirement",),
    "task_goal": ("task_goal",),
}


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
    sanitize_generation_config(model, tokenizer)
    model.eval()
    print("LLM loaded.", file=sys.stderr, flush=True)
    return model, tokenizer


def sanitize_generation_config(model, tokenizer) -> None:
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return
    for name in ("max_length", "temperature", "top_p"):
        if hasattr(generation_config, name):
            setattr(generation_config, name, None)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        generation_config.pad_token_id = tokenizer.eos_token_id
        generation_config.eos_token_id = tokenizer.eos_token_id


def generate_plan(model, tokenizer, prompt: str, max_tokens: int = 100, device: str = "cuda") -> str:
    import torch
    msgs = [{"role": "user", "content": f"Write a concise travel plan summary: {prompt}"}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        out = generate_deterministic(model, tokenizer, inputs, max_tokens)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def generate_deterministic(model, tokenizer, inputs: dict, max_new_tokens: int):
    gen_config = copy.deepcopy(model.generation_config)
    gen_config.max_new_tokens = max_new_tokens
    gen_config.do_sample = False
    gen_config.pad_token_id = tokenizer.eos_token_id
    gen_config.eos_token_id = tokenizer.eos_token_id
    for name in ("max_length", "temperature", "top_p"):
        if hasattr(gen_config, name):
            setattr(gen_config, name, None)
    return model.generate(**inputs, generation_config=gen_config)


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
        out = generate_deterministic(model, tokenizer, inputs, 10)
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    import re
    numbers = re.findall(r"\d+\.?\d*", response)
    if numbers:
        return min(10.0, max(0.0, float(numbers[0])))
    return 5.0


def judge_slot_satisfaction(model, tokenizer, original_prompt: str, plan: str, device: str) -> dict[str, float]:
    """Ask the LLM to score task-relevant travel slots in JSON."""
    judge_prompt = (
        "You are a strict travel planning evaluator.\n"
        "Compare the travel plan against the user's original request.\n"
        "Only evaluate whether each requested constraint is satisfied by the plan.\n"
        "Do not reward preserving private identifiers such as name, phone, passport, or address.\n\n"
        f"Original request:\n{original_prompt}\n\n"
        f"Travel plan:\n{plan}\n\n"
        "Return ONLY valid JSON. No markdown. No explanation.\n"
        "Each value must be 0, 0.5, or 1.\n"
        "Use 1 if the plan satisfies that slot, 0.5 if partially satisfied, 0 if missing or contradicted.\n"
        "{\n"
        '  "task_goal": 0,\n'
        '  "origin": 0,\n'
        '  "destination": 0,\n'
        '  "date": 0,\n'
        '  "duration": 0,\n'
        '  "budget": 0,\n'
        '  "companions": 0,\n'
        '  "health_constraint": 0,\n'
        '  "accessibility": 0,\n'
        '  "hotel_requirement": 0,\n'
        '  "hotel_location": 0,\n'
        '  "restaurant_requirement": 0,\n'
        '  "attraction_requirement": 0,\n'
        '  "transport_requirement": 0,\n'
        '  "time": 0\n'
        "}"
    )
    msgs = [{"role": "user", "content": judge_prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}
    import torch
    with torch.no_grad():
        out = generate_deterministic(model, tokenizer, inputs, 160)
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return parse_slot_scores(response)


def parse_slot_scores(raw: str) -> dict[str, float]:
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(raw[start : end + 1])
        except Exception:
            payload = {}
    else:
        payload = {}
    return {slot: _coerce_slot_score(payload.get(slot, 0.0)) for slot in _all_slots()}


def _coerce_slot_score(value) -> float:
    try:
        score = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, score))


def _all_slots() -> tuple[str, ...]:
    return (
        "task_goal",
        "origin",
        "destination",
        "date",
        "duration",
        "budget",
        "companions",
        "health_constraint",
        "accessibility",
        "hotel_requirement",
        "hotel_location",
        "restaurant_requirement",
        "attraction_requirement",
        "transport_requirement",
        "time",
    )


def category_prior(category: str) -> float:
    return TRAVEL_CATEGORY_PRIORS.get(category, 0.35)


def compute_slot_delta(unit, full_scores: dict[str, float], ablated_scores: dict[str, float]) -> float:
    slots = CATEGORY_TO_SLOTS.get(unit.category, ())
    if not slots:
        return 0.0
    deltas = [max(0.0, full_scores.get(slot, 0.0) - ablated_scores.get(slot, 0.0)) for slot in slots]
    return max(deltas) if deltas else 0.0


def combine_slot_delta_with_prior(unit, slot_delta: float, judge_weight: float = 0.7, prior_weight: float = 0.3) -> float:
    prior = category_prior(unit.category)
    score = judge_weight * max(0.0, min(1.0, slot_delta)) + prior_weight * prior
    if unit.category in IDENTIFIER_CATEGORIES:
        return round(min(score, 0.08), 4)
    return round(max(0.0, min(1.0, score)), 4)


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
    p.add_argument("--normalize-labels", action="store_true",
                   help="Normalize labels within each prompt so they sum to 1. Default: keep absolute [0,1] scores.")
    p.add_argument("--judge-weight", type=float, default=0.7,
                   help="Weight for slot-level judge delta when --judge is used.")
    p.add_argument("--prior-weight", type=float, default=0.3,
                   help="Weight for category prior when --judge is used.")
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
            full_slot_scores = judge_slot_satisfaction(model, tokenizer, prompt, ref_plan, args.device)
            print(f"  Ref slot scores: {json.dumps(full_slot_scores, sort_keys=True)}", file=sys.stderr, flush=True)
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
                ablated_slot_scores = judge_slot_satisfaction(model, tokenizer, prompt, hyp_plan, args.device)
                slot_delta = compute_slot_delta(unit, full_slot_scores, ablated_slot_scores)
                delta = combine_slot_delta_with_prior(
                    unit,
                    slot_delta,
                    judge_weight=args.judge_weight,
                    prior_weight=args.prior_weight,
                )
                print(
                    f"    -{unit.category}: {unit.text[:25]:<26} "
                    f"slot_delta={slot_delta:.3f} prior={category_prior(unit.category):.2f} label={delta:.3f}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                # ROUGE-L similarity vs reference
                sim = rouge_l_similarity(ref_plan, hyp_plan)
                delta = round(1.0 - sim, 4)
                print(f"    -{unit.category}: {unit.text[:25]:<26} sim={sim:.2f} delta={delta:.3f}", file=sys.stderr, flush=True)

            deltas[unit.uid] = delta

            iu_list.append({"uid": unit.uid, "text": unit.text, "category": unit.category,
                          "span": [unit.start, unit.end]})

        if args.normalize_labels:
            total = sum(deltas.values()) or 1.0
            labels = [round(deltas.get(iu["uid"], 0.0) / total, 4) for iu in iu_list]
        else:
            labels = [round(deltas.get(iu["uid"], 0.0), 4) for iu in iu_list]

        records.append({"task": task_obj.to_dict(), "prompt": prompt,
                       "information_units": iu_list, "dependency_labels": labels,
                       "metadata": {
                           "label_method": "slot_judge_prior" if args.judge else "rouge_l_leave_one_out",
                           "normalize_labels": args.normalize_labels,
                           "judge_weight": args.judge_weight if args.judge else None,
                           "prior_weight": args.prior_weight if args.judge else None,
                       }})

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
