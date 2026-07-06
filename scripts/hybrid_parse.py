#!/usr/bin/env python3
"""Hybrid parser: rule-based extraction + local LLM refinement on low-confidence samples.

Usage:
    # First switch to GPU environment
    conda activate prism

    # Run hybrid parsing on tourism prompts
    python scripts/hybrid_parse.py \
        --input data/travel_privacy_prompts.txt \
        --output data/travel_privacy_hybrid.json \
        --max-llm-samples 50 \
        --device cuda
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


# ---- LLM refinement prompt ----
LLM_SYSTEM = """You refine Information Unit extraction from travel prompts.
Categories: task_goal, person_name, address, id_doc, phone,
route_origin, route_destination, destination, travel_date, departure_time,
trip_duration, companions, travelling_with_baby, budget, budget_level,
stars (hotel_stars), feature (hotel_feature), hotel_location_constraint,
attraction_preference, restaurant_food, transport_need,
health_cond, health_negation, accessibility_need, city, day.

Rules:
- task_goal: short intent phrase (e.g. "I'm looking to book a trip")
- route_origin/destination: city in "from X to Y"
- travel_date: ISO dates like 2026-07-25
- trip_duration: "7 days" or "5-day holiday"
- budget: monetary amount
- person_name: person's full name only
- id_doc: "passport XXXXXX"
- companions: who is travelling with
- health_cond: health issues
- health_negation: "no particular health concerns"

Return ONLY a JSON array. No explanation."""

LLM_USER_TEMPLATE = """Refine these rule-extracted IUs. Add missing ones, fix wrong categories, remove false matches.

Prompt: {prompt}

Current rule-based IUs:
{current_ius}

Return the corrected JSON array with fields: id, text, category."""


class HybridParser:
    """Rule parser + optional LLM refinement."""

    def __init__(self, model_path: str | None = None, device: str = "cpu"):
        self.rule_parser = RuleInformationParser()
        self.llm_pipe = None
        self.model_path = model_path
        self.device = device
        if model_path:
            self._load_llm()

    def _load_llm(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        print(f"Loading LLM from {self.model_path} on {self.device}...", file=sys.stderr, flush=True)
        self.llm_tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )
        if self.device == "cuda":
            self.llm_model = self.llm_model.cuda()
        self.llm_model.eval()
        print("LLM loaded.", file=sys.stderr, flush=True)

    def parse(self, prompt: str, task: Task, force_llm: bool = False) -> list[dict]:
        # Step 1: Rule-based parsing
        rule_units = self.rule_parser.parse(prompt, task)
        rule_ius = [
            {"id": u.uid, "text": u.text, "category": u.category, "span": [u.start, u.end]}
            for u in rule_units
        ]

        # Decide if LLM refinement is needed
        needs_llm = force_llm or len(rule_ius) < 5 or self._has_quality_issues(rule_ius, prompt)

        if not needs_llm or self.llm_pipe is None:
            return rule_ius

        # Step 2: LLM refinement
        return self._llm_refine(prompt, rule_ius)

    def _has_quality_issues(self, ius: list[dict], prompt: str) -> bool:
        """Check if rule output likely has quality issues."""
        if len(ius) <= 2:
            return True
        # Check for false person_name matches
        for iu in ius:
            if iu["category"] == "person_name":
                text = iu["text"].lower()
                if any(w in text for w in ("coming", "going", "bringing", "with my", "from")):
                    return True
        # Check task_goal quality
        task_goals = [iu for iu in ius if iu["category"] == "task_goal"]
        for tg in task_goals:
            if len(tg["text"]) > 60:
                return True
        return False

    def _llm_refine(self, prompt: str, rule_ius: list[dict]) -> list[dict]:
        import torch

        current = json.dumps(rule_ius, ensure_ascii=False, indent=2)
        user_msg = LLM_USER_TEMPLATE.format(prompt=prompt, current_ius=current)

        messages = [
            {"role": "system", "content": LLM_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        chat_text = self.llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.llm_tokenizer(chat_text, return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}

        try:
            with torch.no_grad():
                outputs = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=400,
                    do_sample=False,
                    pad_token_id=self.llm_tokenizer.eos_token_id,
                )
            content = self.llm_tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            refined = self._extract_json(content)
            if refined and len(refined) >= 2:
                return refined
        except Exception as e:
            print(f"  LLM refinement failed: {e}", file=sys.stderr, flush=True)

        return rule_ius  # fallback to rule

    def _extract_json(self, text: str) -> list[dict] | None:
        import re

        # Find JSON array
        m = re.search(r"\[[\s\S]*\]", text)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def main():
    p = argparse.ArgumentParser(description="Hybrid rule+LLM parser for tourism prompts")
    p.add_argument("--input", default="data/travel_privacy_prompts.txt")
    p.add_argument("--output", default="data/travel_privacy_hybrid.json")
    p.add_argument("--model-path", default=None, help="Local LLM model path")
    p.add_argument("--max-llm-samples", type=int, default=50, help="Max prompts to refine with LLM")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--demo", action="store_true", help="Show demo prompts only")
    args = p.parse_args()

    # Load prompts
    with open(args.input, encoding="utf-8") as f:
        prompts = [p.strip() for p in f.read().split("\n\n") if p.strip()]

    task = Task("t1", "travel_planning", "help")

    if args.demo:
        # Quick demo with rule parser only
        parser = HybridParser()
        for prompt in prompts[:5]:
            ius = parser.parse(prompt, task)
            print(f"\n>>> {prompt[:100]}...")
            for iu in ius:
                print(f"  [{iu['category']:<22}] {iu['text']}")
        return

    # Full hybrid parsing
    if args.model_path:
        model_path = args.model_path
    else:
        # Auto-detect Qwen cache
        from pathlib import Path
        cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
        snaps = list(cache.glob("snapshots/*"))
        if snaps:
            model_path = str(snaps[0])
        else:
            model_path = "Qwen/Qwen2.5-0.5B-Instruct"

    parser = HybridParser(model_path=model_path, device=args.device)

    results = []
    llm_count = 0
    started = time.time()

    for i, prompt in enumerate(prompts):
        force_llm = llm_count < args.max_llm_samples and (
            i % max(1, len(prompts) // args.max_llm_samples) == 0
        )
        ius = parser.parse(prompt, task, force_llm=force_llm)
        if force_llm:
            llm_count += 1
        results.append({"prompt": prompt, "information_units": ius, "source": "llm" if force_llm else "rule"})

        if (i + 1) % 200 == 0:
            elapsed = time.time() - started
            print(f"  {i+1}/{len(prompts)} prompts ({llm_count} LLM refined), {elapsed:.0f}s", file=sys.stderr, flush=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - started
    rule_count = len(prompts) - llm_count
    print(f"\nDone: {len(prompts)} prompts ({rule_count} rule, {llm_count} LLM) in {elapsed:.0f}s", flush=True)
    print(f"Output: {args.output}", flush=True)


if __name__ == "__main__":
    main()
