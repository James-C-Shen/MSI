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

from te_msi.dependency.category_normalizer import normalize_unit_category, normalize_iu_category  # noqa: E402
from te_msi.dependency.label_calibrator import (  # noqa: E402
    MEDICAL_CATEGORY_PRIORS,
    calibrate_medical_dependency_label,
    explain_dependency_label,
)
from te_msi.dependency.medical_schema import detect_medical_task_schema  # noqa: E402
from te_msi.dependency.medical_shapley import (  # noqa: E402
    compute_medical_schema_loo_labels,
    compute_monte_carlo_medical_schema_shapley,
)
from te_msi.dependency.schema_shapley import (  # noqa: E402
    compute_monte_carlo_schema_shapley,
    compute_schema_loo_labels,
    normalize_shapley_scores,
)
from te_msi.dependency.semantic_dedupe import semantic_dedupe_units  # noqa: E402
from te_msi.dependency.travel_schema import detect_travel_task_schema  # noqa: E402
from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.schemas import Task  # noqa: E402


IDENTIFIER_CATEGORIES = {
    "person_name", "phone_number", "email_address", "id_doc",
    "account_number", "address", "username",
}

TRAVEL_CATEGORY_PRIORS = {
    "person_name": 0.03,
    "phone_number": 0.02,
    "email_address": 0.02,
    "id_doc": 0.02,
    "address": 0.05,
    "task_goal": 0.70,
    "route_origin": 0.90,
    "route_destination": 0.95,
    "destination": 0.95,
    "city": 0.75,
    "travel_date": 0.95,
    "duration": 0.90,
    "departure_time": 0.85,
    "budget": 0.90,
    "budget_level": 0.45,
    "hotel_stars": 0.70,
    "hotel_feature": 0.65,
    "hotel_location_constraint": 0.70,
    "companion": 0.60,
    "health_cond": 0.90,
    "health_negation": 0.25,
    "accessibility_need": 0.80,
    "attraction_preference": 0.60,
    "cuisine_preference": 0.60,
    "restaurant_requirement": 0.60,
    "transport_need": 0.70,
    "taxi_destination": 0.65,
    "avoidance_constraint": 0.65,
    "special_request": 0.55,
}

CATEGORY_TO_SLOTS = {
    "route_origin": ("origin",),
    "route_destination": ("destination",),
    "destination": ("destination",),
    "city": ("destination", "hotel_location"),
    "travel_date": ("date",),
    "duration": ("duration",),
    "budget": ("budget",),
    "health_cond": ("health_constraint",),
    "health_negation": ("health_constraint",),
    "accessibility_need": ("accessibility",),
    "companion": ("companions",),
    "travelling_with_baby": ("companions", "health_constraint"),
    "hotel_stars": ("hotel_requirement",),
    "hotel_feature": ("hotel_requirement",),
    "hotel_location_constraint": ("hotel_location", "hotel_requirement"),
    "cuisine_preference": ("restaurant_requirement",),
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
    return TRAVEL_CATEGORY_PRIORS.get(normalize_iu_category(category), 0.35)


def medical_category_prior(category: str) -> float:
    return MEDICAL_CATEGORY_PRIORS.get(normalize_iu_category(category, task_type="medical_diagnosis"), 0.35)


def compute_slot_delta(unit, full_scores: dict[str, float], ablated_scores: dict[str, float]) -> float:
    slots = CATEGORY_TO_SLOTS.get(normalize_iu_category(unit.category), ())
    if not slots:
        return 0.0
    deltas = [max(0.0, full_scores.get(slot, 0.0) - ablated_scores.get(slot, 0.0)) for slot in slots]
    return max(deltas) if deltas else 0.0


def combine_slot_delta_with_prior(unit, slot_delta: float, judge_weight: float = 0.7, prior_weight: float = 0.3) -> float:
    prior = category_prior(unit.category)
    score = judge_weight * max(0.0, min(1.0, slot_delta)) + prior_weight * prior
    if normalize_iu_category(unit.category) in IDENTIFIER_CATEGORIES:
        return round(min(score, 0.08), 4)
    return round(max(0.0, min(1.0, score)), 4)


def build_ablated_prompt(original: str, start: int | None, end: int | None) -> str:
    if start is not None and end is not None and start >= 0 and end > start:
        return original[:start] + " " + original[end:]
    return original


def normalize_units(units: list, task_type: str | None = None) -> list:
    """Normalize IU categories in-place and return the same list."""
    for unit in units:
        normalize_unit_category(unit, task_type=task_type)
    return units


def _unit_uid(unit) -> str:
    return str(getattr(unit, "uid", getattr(unit, "id", "")))


def _unit_text(unit) -> str:
    return str(getattr(unit, "text", getattr(unit, "raw_content", "")))


def _unit_category(unit) -> str:
    return normalize_iu_category(str(getattr(unit, "category", getattr(unit, "semantic_category", ""))))


def _unit_category_for_task(unit, task_type: str | None = None) -> str:
    return normalize_iu_category(
        str(getattr(unit, "category", getattr(unit, "semantic_category", ""))),
        task_type=task_type,
    )


def _schema_scores_for_mode(
    units: list,
    schema,
    label_mode: str,
    shapley_samples: int,
    shapley_normalize: str,
    seed: int,
) -> dict[str, float]:
    if label_mode == "schema_loo":
        scores = compute_schema_loo_labels(units, schema)
    elif label_mode in {"schema_shapley", "schema_shapley_calibrated"}:
        scores = compute_monte_carlo_schema_shapley(
            units,
            schema,
            num_samples=shapley_samples,
            seed=seed,
        )
    else:
        scores = {_unit_uid(unit): 0.0 for unit in units}
    return normalize_shapley_scores(scores, shapley_normalize)


def _medical_schema_scores_for_mode(
    units: list,
    schema,
    label_mode: str,
    shapley_samples: int,
    shapley_normalize: str,
    seed: int,
    prompt: str,
) -> dict[str, float]:
    if label_mode == "schema_loo":
        scores = compute_medical_schema_loo_labels(units, schema, prompt=prompt)
    elif label_mode in {"schema_shapley", "schema_shapley_calibrated", "medical_schema_shapley_calibrated"}:
        scores = compute_monte_carlo_medical_schema_shapley(
            units,
            schema,
            num_samples=shapley_samples,
            seed=seed,
            prompt=prompt,
        )
    else:
        scores = {_unit_uid(unit): 0.0 for unit in units}
    return normalize_shapley_scores(scores, shapley_normalize)


def build_medical_dependency_record(
    prompt: str,
    units: list,
    task_type: str = "medical_diagnosis",
    instruction: str = "What is the likely diagnosis?",
    label_mode: str = "schema_shapley_calibrated",
    shapley_samples: int = 64,
    shapley_normalize: str = "max",
    schema_alpha: float = 0.75,
    prior_gamma: float = 0.25,
    seed: int = 42,
) -> dict:
    """Build a medical dependency-label record without LLM judging."""
    normalize_units(units, task_type=task_type)
    schema = detect_medical_task_schema(prompt, units, task_type=task_type)
    schema_scores = _medical_schema_scores_for_mode(
        units,
        schema,
        label_mode,
        shapley_samples,
        shapley_normalize,
        seed,
        prompt,
    )
    labels: list[float] = []
    iu_list: list[dict] = []
    debug: list[dict] = []
    for unit in units:
        uid = _unit_uid(unit)
        category = _unit_category_for_task(unit, task_type=task_type)
        schema_score = schema_scores.get(uid, 0.0)
        prior = medical_category_prior(category)
        final_label, explanation = calibrate_medical_dependency_label(
            unit,
            schema,
            schema_score,
            prior,
            prompt=prompt,
            alpha=schema_alpha,
            gamma=prior_gamma,
        )
        labels.append(final_label)
        iu_list.append(
            {
                "uid": uid,
                "text": _unit_text(unit),
                "category": category,
                "span": [getattr(unit, "start", None), getattr(unit, "end", None)],
            }
        )
        debug.append(
            {
                "uid": uid,
                "text": _unit_text(unit),
                "category": category,
                **explanation,
            }
        )

    task_obj = Task("shapley", task_type, instruction, domain="medical")
    return {
        "task": task_obj.to_dict(),
        "prompt": prompt,
        "information_units": iu_list,
        "dependency_labels": labels,
        "label_debug": debug,
        "metadata": {
            "label_method": label_mode,
            "schema_task_type": schema.task_type,
            "shapley_samples": shapley_samples,
            "shapley_normalize": shapley_normalize,
            "schema_alpha": schema_alpha,
            "prior_gamma": prior_gamma,
            "llm_judge_enabled": False,
        },
    }


def build_schema_dependency_record(
    prompt: str,
    units: list,
    task_type: str = "travel_planning",
    instruction: str = "help plan",
    judge_deltas: dict[str, float] | None = None,
    label_mode: str = "schema_shapley_calibrated",
    shapley_samples: int = 64,
    shapley_normalize: str = "max",
    schema_alpha: float = 0.60,
    judge_beta: float = 0.25,
    prior_gamma: float = 0.15,
    seed: int = 42,
    enable_semantic_dedupe: bool = False,
    enable_constraint_strength: bool = False,
) -> dict:
    """Build a dependency-label record from parsed IUs using schema labeling."""
    if task_type == "medical_diagnosis":
        return build_medical_dependency_record(
            prompt=prompt,
            units=units,
            task_type=task_type,
            instruction=instruction,
            label_mode=label_mode,
            shapley_samples=shapley_samples,
            shapley_normalize=shapley_normalize,
            schema_alpha=schema_alpha,
            prior_gamma=prior_gamma,
            seed=seed,
        )

    normalize_units(units, task_type=task_type)
    schema = detect_travel_task_schema(prompt, units)
    if enable_semantic_dedupe:
        units = semantic_dedupe_units(units, schema=schema, prompt=prompt)
        schema = detect_travel_task_schema(prompt, units)
    schema_scores = _schema_scores_for_mode(
        units,
        schema,
        label_mode,
        shapley_samples,
        shapley_normalize,
        seed,
    )
    judge_deltas = judge_deltas or {}
    labels: list[float] = []
    iu_list: list[dict] = []
    debug: list[dict] = []

    for unit in units:
        uid = _unit_uid(unit)
        category = _unit_category(unit)
        schema_score = schema_scores.get(uid, 0.0)
        judge_delta = max(0.0, min(1.0, judge_deltas.get(uid, 0.0)))
        prior = category_prior(category)

        if label_mode == "old_judge_prior":
            final_label = combine_slot_delta_with_prior(unit, judge_delta)
            explanation = None
        elif label_mode in {"schema_loo", "schema_shapley"}:
            final_label = round(max(0.0, min(1.0, schema_score)), 4)
            explanation = None
        elif label_mode == "schema_shapley_calibrated":
            explanation = explain_dependency_label(
                unit,
                schema,
                schema_score,
                judge_delta,
                prior,
                alpha=schema_alpha,
                beta=judge_beta,
                gamma=prior_gamma,
                prompt=prompt,
                all_units=units,
                apply_constraint_strength=enable_constraint_strength,
            )
            final_label = explanation.final_label
        else:
            raise ValueError(f"Unsupported label mode: {label_mode}")

        labels.append(final_label)
        iu_list.append(
            {
                "uid": uid,
                "text": _unit_text(unit),
                "category": category,
                "span": [getattr(unit, "start", None), getattr(unit, "end", None)],
            }
        )
        debug.append(
            {
                "uid": uid,
                "text": _unit_text(unit),
                "category": category,
                "aligned_slots": explanation.aligned_slots if explanation else [],
                "schema_score": round(schema_score, 4),
                "judge_delta": round(judge_delta, 4),
                "category_prior": round(prior, 4),
                "floor_applied": explanation.floor_applied if explanation else None,
                "cap_applied": explanation.cap_applied if explanation else None,
                "final_label": final_label,
            }
        )

    task_obj = Task("shapley", task_type, instruction)
    return {
        "task": task_obj.to_dict(),
        "prompt": prompt,
        "information_units": iu_list,
        "dependency_labels": labels,
        "label_debug": debug,
        "metadata": {
            "label_method": label_mode,
            "schema_task_type": schema.task_type,
            "shapley_samples": shapley_samples,
            "shapley_normalize": shapley_normalize,
            "schema_alpha": schema_alpha if label_mode == "schema_shapley_calibrated" else None,
            "judge_beta": judge_beta if label_mode == "schema_shapley_calibrated" else None,
            "prior_gamma": prior_gamma if label_mode == "schema_shapley_calibrated" else None,
        },
    }


def load_input_prompts(input_path: str | None, num_prompts: int, seed: int) -> list[str]:
    import random

    if input_path:
        path = Path(input_path)
        raw_lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        prompts: list[str] = []
        if path.suffix.lower() == ".jsonl":
            for line in raw_lines:
                payload = json.loads(line)
                prompts.append(str(payload.get("prompt", payload.get("text", ""))).strip())
        else:
            text = path.read_text(encoding="utf-8")
            prompts = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
        return [prompt for prompt in prompts if prompt][:num_prompts]

    with open("data/travel_privacy_prompts.txt", encoding="utf-8") as f:
        all_prompts = [p.strip() for p in f.read().split("\n\n") if p.strip()]
    all_prompts.sort(key=len)
    pool = all_prompts[: len(all_prompts) // 2]
    rng = random.Random(seed)
    return rng.sample(pool, min(num_prompts, len(pool)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None, help="Optional .txt/.jsonl prompt file")
    p.add_argument("--num-prompts", type=int, default=10)
    p.add_argument("--output", default="data/shapley_train.jsonl")
    p.add_argument("--task-type", default="travel_planning")
    p.add_argument("--instruction", default="help plan")
    p.add_argument("--device", default="cpu")
    p.add_argument("--model-path", default=None)
    p.add_argument("--judge", action="store_true",
                   help="Use LLM as judge (0-10 score) instead of ROUGE similarity")
    p.add_argument(
        "--label-mode",
        choices=["old_judge_prior", "schema_loo", "schema_shapley", "schema_shapley_calibrated", "medical_schema_shapley_calibrated"],
        default="schema_shapley_calibrated",
    )
    p.add_argument("--normalize-labels", action="store_true",
                   help="Normalize labels within each prompt so they sum to 1. Default: keep absolute [0,1] scores.")
    p.add_argument("--judge-weight", type=float, default=0.7,
                   help="Weight for slot-level judge delta when --judge is used.")
    p.add_argument("--prior-weight", type=float, default=0.3,
                   help="Weight for category prior when --judge is used.")
    p.add_argument("--schema-alpha", type=float, default=0.60)
    p.add_argument("--judge-beta", type=float, default=0.25)
    p.add_argument("--prior-gamma", type=float, default=0.15)
    p.add_argument("--shapley-samples", type=int, default=64)
    p.add_argument("--medical-shapley-samples", type=int, default=64)
    p.add_argument("--shapley-normalize", choices=["none", "max", "sum"], default="max")
    p.add_argument("--disable-llm-judge", action="store_true")
    p.add_argument("--enable-semantic-dedupe", action="store_true")
    p.add_argument("--enable-constraint-strength", action="store_true")
    p.add_argument("--debug-alignment", action="store_true")
    p.add_argument("--keep-old-fields", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    prompts = load_input_prompts(args.input, args.num_prompts, args.seed)

    # LLM
    use_llm_judge = args.task_type != "medical_diagnosis" and not args.disable_llm_judge and args.label_mode in {
        "old_judge_prior",
        "schema_shapley_calibrated",
    }
    model = None
    tokenizer = None
    if use_llm_judge:
        if args.model_path:
            model_path = args.model_path
        else:
            cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
            snaps = list(cache.glob("snapshots/*"))
            model_path = str(snaps[0]) if snaps else "Qwen/Qwen2.5-0.5B-Instruct"
        model, tokenizer = load_llm(model_path, args.device)

    parser = RuleInformationParser()
    task_obj = Task("shapley", args.task_type, args.instruction)
    records = []

    for idx, prompt in enumerate(prompts):
        print(f"\n[{idx+1}/{len(prompts)}] {prompt[:100]}...", file=sys.stderr, flush=True)

        units = parser.parse(prompt, task_obj)
        normalize_units(units, task_type=args.task_type)
        if len(units) < 3:
            continue

        full_slot_scores: dict[str, float] = {}
        ref_plan = ""
        if use_llm_judge and model is not None and tokenizer is not None:
            ref_plan = generate_plan(model, tokenizer, prompt, max_tokens=150, device=args.device)
            full_slot_scores = judge_slot_satisfaction(model, tokenizer, prompt, ref_plan, args.device)
            print(f"  Ref slot scores: {json.dumps(full_slot_scores, sort_keys=True)}", file=sys.stderr, flush=True)
        elif args.label_mode == "old_judge_prior":
            ref_plan = ""
        elif args.task_type != "medical_diagnosis" and args.label_mode not in {"schema_loo", "schema_shapley", "schema_shapley_calibrated"}:
            ref_plan = generate_plan(model, tokenizer, prompt, max_tokens=150, device=args.device)
            print(f"  Ref plan: {ref_plan[:120]}...", file=sys.stderr, flush=True)

        # Leave-one-out
        judge_deltas = {}
        for unit in units:
            if use_llm_judge and model is not None and tokenizer is not None:
                ablated = build_ablated_prompt(prompt, unit.start, unit.end)
                if not ablated.strip() or ablated == prompt:
                    continue
                hyp_plan = generate_plan(model, tokenizer, ablated, max_tokens=150, device=args.device)
                ablated_slot_scores = judge_slot_satisfaction(model, tokenizer, prompt, hyp_plan, args.device)
                judge_deltas[unit.uid] = compute_slot_delta(unit, full_slot_scores, ablated_slot_scores)
            elif args.task_type != "medical_diagnosis" and args.label_mode not in {"schema_loo", "schema_shapley", "schema_shapley_calibrated"}:
                ablated = build_ablated_prompt(prompt, unit.start, unit.end)
                if not ablated.strip() or ablated == prompt:
                    continue
                hyp_plan = generate_plan(model, tokenizer, ablated, max_tokens=150, device=args.device)
                judge_deltas[unit.uid] = round(1.0 - rouge_l_similarity(ref_plan, hyp_plan), 4)

        record = build_schema_dependency_record(
            prompt=prompt,
            units=units,
            task_type=args.task_type,
            instruction=args.instruction,
            judge_deltas=judge_deltas,
            label_mode=args.label_mode,
            shapley_samples=args.medical_shapley_samples if args.task_type == "medical_diagnosis" else args.shapley_samples,
            shapley_normalize=args.shapley_normalize,
            schema_alpha=args.schema_alpha,
            judge_beta=args.judge_beta,
            prior_gamma=args.prior_gamma,
            seed=args.seed + idx,
            enable_semantic_dedupe=args.enable_semantic_dedupe,
            enable_constraint_strength=args.enable_constraint_strength,
        )

        if args.normalize_labels:
            total = sum(record["dependency_labels"]) or 1.0
            record["dependency_labels"] = [round(value / total, 4) for value in record["dependency_labels"]]
            record["metadata"]["normalize_labels"] = True
        else:
            record["metadata"]["normalize_labels"] = False
        record["metadata"]["llm_judge_enabled"] = use_llm_judge
        record["metadata"]["keep_old_fields"] = args.keep_old_fields
        record["metadata"]["semantic_dedupe_enabled"] = args.enable_semantic_dedupe
        record["metadata"]["constraint_strength_enabled"] = args.enable_constraint_strength
        if args.debug_alignment:
            print(json.dumps(record["label_debug"], ensure_ascii=False, indent=2), file=sys.stderr)
        records.append(record)

        summary = ", ".join(
            f"{iu['category']}={d:.3f}"
            for iu, d in zip(record["information_units"], record["dependency_labels"])
        )
        print(f"  Shapley: {summary}", file=sys.stderr, flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nDone: {len(records)} -> {out_path}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
