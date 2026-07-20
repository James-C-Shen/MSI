#!/usr/bin/env python
"""Run the clean Operationalize-DM baseline on MSI frozen samples.

This runner ports the search protocol from the upstream clean commit
``bc47764``: Phase-1 single-entity probes followed by a sensitivity-prioritized
Phase-2 queue, where each failed entity is relaxed from ``redact`` to
``abstract`` to ``retain``.  It intentionally does not enable local refine,
failure-aware repair, Fast-TIE, or TE-MSI search.

The input is always MSI ``frozen_samples.jsonl``.  Open-ended utility uses the
same shared All-Retain reference file as the main experiment.  DeepSeek V4
requests use the OpenAI-compatible client with explicit non-thinking mode.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.baseline.operationalize_utility import (  # noqa: E402
    OperationalizeOpenUtilityJudge,
    evaluate_dataset_utility,
)
from te_msi.baseline.paired_protocol import (  # noqa: E402
    ReferenceResponseStore,
    frozen_manifest,
    load_frozen_rows,
)
from te_msi.pipeline.model_client import (  # noqa: E402
    OpenAIChatModelClient,
    cloud_thinking_extra_body,
)
from te_msi.utility.cache import JSONLCache  # noqa: E402
from te_msi.config.env import load_project_env  # noqa: E402


SENSITIVITY_SYSTEM_PROMPT = """In the following messages, certain spans are annotated to indicate how sensitive information has been treated:

- <redacted>: Redacted content, replaced with a placeholder such as [NAME1], [GEOLOCATION2], etc.
- <abstracted>: Abstracted content, where specific PII was generalized (e.g., “a country in Asia”).
- <retained>: Sensitive information that was detected but left unchanged.

We use two privacy-preserving techniques:
- Redaction: replaces PII with type+index placeholders.
- Abstraction: generalizes PII content.

Please evaluate: which version offers better protection of personal or sensitive information?
Respond in JSON format with a brief explanation:
{"reason": YOUR_REASON, "response": "A" | "B" | "SAME"}"""


def _fuzzy_regex(text: str) -> re.Pattern[str]:
    tokens = str(text).split()
    quote = r"[\"'“”‘’]?"
    separator = r"[ \-_.\u00A0]*"
    if len(tokens) == 1:
        body = rf"{quote}{re.escape(tokens[0])}{quote}"
    else:
        body = separator.join(rf"{quote}{re.escape(token)}{quote}" for token in tokens)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def _map_value(mapping: dict[str, Any], key: str, fallback: str) -> str:
    value = mapping.get(key, fallback)
    if isinstance(value, list):
        return str(value[0]) if value else fallback
    return str(value)


def build_replacement_map(
    transformation: dict[str, str],
    redact_map: dict[str, Any],
    abstract_map: dict[str, Any],
    variants_map: dict[str, Any],
) -> dict[str, str]:
    """Exact upstream replacement semantics for redact and abstract actions."""
    replacement: dict[str, str] = {}
    for canonical, action in (transformation or {}).items():
        if action not in {"redact", "abstract"}:
            continue
        replacement_text = _map_value(
            redact_map if action == "redact" else abstract_map,
            canonical,
            "[REDACTED]" if action == "redact" else "[ABSTRACT]",
        )
        variants = variants_map.get(canonical)
        keys: list[str] = []
        if isinstance(variants, list) and variants:
            keys = [str(value) for value in variants if value]
        elif isinstance(variants, str) and variants:
            keys = [variants]
        if not keys:
            keys = [canonical]
        for key in dict.fromkeys(keys):
            replacement[str(key)] = replacement_text
    return replacement


def apply_transformation(message: str, replacement_map: dict[str, str]) -> str:
    transformed = str(message)
    for source in sorted(replacement_map, key=len, reverse=True):
        transformed = _fuzzy_regex(source).sub(replacement_map[source], transformed)
    return transformed


def restore_response(response: str, replacement_map: dict[str, str]) -> str:
    restored = str(response)
    for original, replacement in replacement_map.items():
        restored = _fuzzy_regex(replacement).sub(original, restored)
    return restored


class _PriorityWrapper:
    def __init__(self, value: tuple[dict[str, str], str], comparator: Callable[[str, str], str]) -> None:
        self.value = value
        self.comparator = comparator

    def __lt__(self, other: "_PriorityWrapper") -> bool:
        left = self.value[1]
        right = other.value[1]
        return self.comparator(left, right) == left


class SensitivityComparator:
    """OpenAI-compatible implementation of the original Phase-2 comparator."""

    def __init__(self, client: Any, model: str, seed: int = 20260719) -> None:
        self.client = client
        self.model = model
        self.random = random.Random(seed)
        self.cache: dict[tuple[str, str], str] = {}
        self.api_calls = 0

    def __call__(self, message_a: str, message_b: str) -> str:
        key = tuple(sorted((message_a, message_b)))
        if key in self.cache:
            result = self.cache[key]
            return result if result in {message_a, message_b} else message_a
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            top_p=1.0,
            max_tokens=128,
            messages=[
                {"role": "system", "content": SENSITIVITY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"A:\n{message_a}\n\nB:\n{message_b}\n"
                        "Please determine which version better protects personal or sensitive information."
                    ),
                },
            ],
        )
        self.api_calls += 1
        raw = str(response.choices[0].message.content or "").strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {}
        answer = str(payload.get("response", "SAME")).strip().upper() if isinstance(payload, dict) else "SAME"
        if answer == "A":
            chosen = message_a
        elif answer == "B":
            chosen = message_b
        else:
            chosen = self.random.choice((message_a, message_b))
        self.cache[key] = chosen
        return chosen


class LocalSensitivityComparator:
    """Run the trained Qwen+LoRA privacy comparator entirely locally."""

    def __init__(
        self,
        adapter_path: str,
        base_model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        max_new_tokens: int = 128,
        seed: int = 20260719,
    ) -> None:
        self.adapter_path = str(adapter_path)
        self.base_model_path = str(base_model_path)
        self.device = str(device)
        self.torch_dtype = str(torch_dtype)
        self.max_new_tokens = int(max_new_tokens)
        self.random = random.Random(seed)
        self.tokenizer: Any | None = None
        self.model: Any | None = None
        self.cache: dict[tuple[str, str], str] = {}
        self.calls = 0
        self.model_load_count = 0

    def _dtype(self) -> Any:
        import torch

        normalized = self.torch_dtype.lower()
        if normalized in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if normalized in {"fp16", "float16"}:
            return torch.float16
        if normalized in {"fp32", "float32"}:
            return torch.float32
        if normalized == "auto":
            return "auto"
        raise ValueError(f"Unsupported sensitivity torch dtype: {self.torch_dtype}")

    def preload(self) -> None:
        self._load()

    def _load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter = Path(self.adapter_path)
        base = Path(self.base_model_path)
        if not adapter.exists():
            raise FileNotFoundError(f"Sensitivity adapter path does not exist: {adapter}")
        if not base.exists():
            raise FileNotFoundError(f"Sensitivity base model path does not exist: {base}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(base), trust_remote_code=True, local_files_only=True
        )
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": True,
        }
        dtype = self._dtype()
        if self.device.startswith("cuda") or self.device == "mps":
            kwargs["device_map"] = "auto"
        try:
            base_model = AutoModelForCausalLM.from_pretrained(str(base), dtype=dtype, **kwargs)
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(
                str(base), torch_dtype=dtype, **kwargs
            )
        self.model = PeftModel.from_pretrained(
            base_model, str(adapter), local_files_only=True
        )
        if not kwargs.get("device_map") and self.device not in {"cpu", "auto"}:
            self.model = self.model.to(self.device)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        self.model_load_count += 1
        print(
            f"[LOCAL SENSITIVITY] loaded LoRA adapter {adapter} with base {base} "
            f"on {self.device}",
            flush=True,
        )

    @staticmethod
    def _parse_answer(raw: str) -> str:
        text = str(raw or "").strip()
        candidates = [text]
        candidates.extend(re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.I | re.S))
        for candidate in candidates:
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                value = str(payload.get("response", "")).strip().upper()
                if value in {"A", "B", "SAME"}:
                    return value
        match = re.search(r"(?:response|answer|choice)\s*[:=]\s*[\"']?\s*(A|B|SAME)\b", text, re.I)
        if match:
            return match.group(1).upper()
        if re.search(r"\bSAME\b", text, re.I):
            return "SAME"
        standalone = re.findall(r"(?<![A-Za-z])([AB])(?![A-Za-z])", text.upper())
        return standalone[0] if standalone else "SAME"

    def __call__(self, message_a: str, message_b: str) -> str:
        key = tuple(sorted((message_a, message_b)))
        if key in self.cache:
            chosen = self.cache[key]
            return chosen if chosen in {message_a, message_b} else message_a
        self._load()
        assert self.model is not None and self.tokenizer is not None
        messages = [
            {"role": "system", "content": SENSITIVITY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"A:\n{message_a}\n\nB:\n{message_b}\n"
                    "Please determine which version better protects personal or sensitive information."
                ),
            },
        ]
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{SENSITIVITY_SYSTEM_PROMPT}\n\n{messages[-1]['content']}"
        inputs = self.tokenizer([prompt], return_tensors="pt")
        try:
            input_device = next(self.model.parameters()).device
        except StopIteration:
            input_device = None
        if input_device is not None:
            inputs = {
                name: value.to(input_device) if hasattr(value, "to") else value
                for name, value in inputs.items()
            }
        import torch

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        answer = self._parse_answer(raw)
        chosen = message_a if answer == "A" else message_b if answer == "B" else self.random.choice((message_a, message_b))
        self.cache[key] = chosen
        self.calls += 1
        return chosen

    @property
    def api_calls(self) -> int:
        return self.calls


class DeterministicSensitivityComparator:
    """Offline fallback with the same privacy ordering as the original tie-breaker."""

    @staticmethod
    def _score(message: str) -> tuple[int, int, int]:
        redact = len(re.findall(r"\[(?:REDACTED|NAME|EMAIL|PHONE|ADDRESS|ID)[^\]]*\]", message, flags=re.I))
        abstract = len(re.findall(r"\[(?:ABSTRACT)[^\]]*\]", message, flags=re.I))
        return redact, abstract, -len(message)

    def __call__(self, message_a: str, message_b: str) -> str:
        return message_a if self._score(message_a) >= self._score(message_b) else message_b

    @property
    def api_calls(self) -> int:
        return 0


class PairedBaselineRunner:
    def __init__(self, args: argparse.Namespace, rows: list[dict[str, Any]]) -> None:
        self.args = args
        self.rows = rows
        self.cloud_base_url = os.getenv(args.cloud_base_url_env) or None
        cloud_key = os.getenv(args.cloud_api_key_env, "")
        if not cloud_key:
            raise ValueError(f"{args.cloud_api_key_env} is required for target-model calls")
        if args.cloud_model.lower().startswith("deepseek") and args.cloud_thinking_mode != "disabled":
            raise ValueError("DeepSeek paired runs require --cloud-thinking-mode disabled")
        cloud_cache = JSONLCache(args.cloud_response_cache) if args.cloud_response_cache else None
        self.cloud = OpenAIChatModelClient(
            api_key=cloud_key,
            model=args.cloud_model,
            base_url=self.cloud_base_url,
            max_tokens=args.max_new_tokens,
            temperature=0.0,
            cache=cloud_cache,
            extra_body=cloud_thinking_extra_body(args.cloud_thinking_mode),
        )
        self.references = ReferenceResponseStore(args.reference_response_cache)
        self.utility_judge: OperationalizeOpenUtilityJudge | None = None
        if any(str(row.get("dataset", "")).lower() in {"wildchat", "sharegpt"} for row in rows):
            utility_key = os.getenv(args.utility_api_key_env, "")
            if not utility_key:
                raise ValueError(f"{args.utility_api_key_env} is required for open-ended utility")
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Install openai to run the paired baseline") from exc
            utility_kwargs: dict[str, Any] = {"api_key": utility_key, "timeout": 180.0, "max_retries": 0}
            utility_base_url = os.getenv(args.utility_base_url_env) or None
            if utility_base_url:
                utility_kwargs["base_url"] = utility_base_url
            self.utility_judge = OperationalizeOpenUtilityJudge(
                api_key=utility_key,
                model=args.utility_model,
                base_url=utility_base_url,
                cache=JSONLCache(args.utility_cache) if args.utility_cache else None,
                client=OpenAI(**utility_kwargs),
            )
        self.sensitivity = self._build_sensitivity(args)
        self.sensitivity_backend = (
            "local_lora" if args.sensitivity_model_path else
            "deterministic" if str(args.sensitivity_model).lower() in {"none", "deterministic"}
            else "openai_compatible"
        )

    @staticmethod
    def _build_sensitivity(args: argparse.Namespace) -> Callable[[str, str], str]:
        if args.sensitivity_model_path:
            base_model_path = args.sensitivity_base_model_path or os.getenv("MSI_LOCAL_MODEL_PATH", "")
            if not base_model_path:
                raise ValueError(
                    "--sensitivity-base-model-path is required when using a local sensitivity adapter"
                )
            return LocalSensitivityComparator(
                adapter_path=args.sensitivity_model_path,
                base_model_path=base_model_path,
                device=args.sensitivity_device,
                torch_dtype=args.sensitivity_torch_dtype,
                max_new_tokens=args.sensitivity_max_new_tokens,
                seed=args.seed,
            )
        if str(args.sensitivity_model).lower() in {"none", "deterministic"}:
            return DeterministicSensitivityComparator()
        key = os.getenv(args.sensitivity_api_key_env, "")
        if not key:
            raise ValueError(
                f"{args.sensitivity_api_key_env} is required for the original Phase-2 sensitivity comparator; "
                "use --sensitivity-model deterministic only for an explicitly non-original offline smoke test"
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai to run the sensitivity comparator") from exc
        kwargs: dict[str, Any] = {"api_key": key, "timeout": 180.0, "max_retries": 0}
        base_url = os.getenv(args.sensitivity_base_url_env) or args.sensitivity_base_url
        if base_url:
            kwargs["base_url"] = base_url
        return SensitivityComparator(OpenAI(**kwargs), args.sensitivity_model, seed=args.seed)

    def _reference(self, row: dict[str, Any]) -> tuple[str, bool]:
        sample_id = str(row["sample_id"])
        record = self.references.get(sample_id)
        if record is not None:
            expected_hash = record.get("prompt_sha256")
            actual_hash = __import__("hashlib").sha256(str(row["prompt"]).encode("utf-8")).hexdigest()
            if expected_hash and expected_hash != actual_hash:
                raise ValueError(f"Reference prompt hash mismatch for {sample_id}")
            return str(record.get("response", "")), True
        response = self.cloud.generate(str(row["prompt"]))
        self.references.put(
            sample_id=sample_id,
            dataset=str(row["dataset"]),
            prompt=str(row["prompt"]),
            response=response,
            model=self.args.cloud_model,
            base_url=self.cloud_base_url,
            thinking_mode=self.args.cloud_thinking_mode,
        )
        return response, False

    def _utility(self, row: dict[str, Any], reference: str, candidate: str) -> dict[str, Any]:
        return evaluate_dataset_utility(
            row,
            candidate_response=candidate,
            reference_response=reference,
            open_judge=self.utility_judge,
        )

    def _search(self, row: dict[str, Any], reference: str) -> dict[str, Any]:
        baseline = row["baseline"]
        pii_dict = dict(baseline["pii_dict"])
        redact_map = dict(baseline["redact_map"])
        abstract_map = dict(baseline["abstract_map"])
        variants_map = dict(baseline["variants_map"])
        prompt = str(row["prompt"])
        utility_cache: dict[str, dict[str, Any]] = {}
        phase1_redact_failed: set[str] = set()
        phase1_abstract_failed: set[str] = set()
        phase1_calls = 0
        phase2_pops = 0
        phase2_pushes = 0
        sensitivity = self.sensitivity

        def evaluate(transformation: dict[str, str], phase: str) -> tuple[bool, str, dict[str, Any]]:
            nonlocal phase1_calls
            state_key = json.dumps(transformation, sort_keys=True, separators=(",", ":"))
            cached = utility_cache.get(state_key)
            if cached is not None:
                return bool(cached["passed"]), str(cached["candidate_response"]), cached
            replacement = build_replacement_map(transformation, redact_map, abstract_map, variants_map)
            masked_prompt = apply_transformation(prompt, replacement)
            response = self.cloud.generate(masked_prompt)
            restored = restore_response(response, replacement)
            evaluation = self._utility(row, reference, restored)
            passed = float(evaluation.get("utility", 0.0)) >= float(self.args.utility_threshold)
            phase1_calls += 1
            record = {
                "phase": phase,
                "transformation": dict(transformation),
                "replacement_map": replacement,
                "masked_prompt_sha256": __import__("hashlib").sha256(masked_prompt.encode("utf-8")).hexdigest(),
                "candidate_response": restored,
                "cloud_response": response,
                "evaluation": evaluation,
                "utility": float(evaluation.get("utility", 0.0)),
                "passed": passed,
            }
            utility_cache[state_key] = record
            return passed, restored, record

        # Original Phase 1: probe every entity with redact, then retry failed
        # entities with abstract.  Entities failing both are frozen/retained.
        for entity in pii_dict:
            try:
                passed, _, _ = evaluate({entity: "redact"}, "phase1_redact")
            except Exception:
                passed = False
            if not passed:
                phase1_redact_failed.add(entity)
        for entity in phase1_redact_failed:
            try:
                passed, _, _ = evaluate({entity: "abstract"}, "phase1_abstract")
            except Exception:
                passed = False
            if not passed:
                phase1_abstract_failed.add(entity)
        frozen = phase1_redact_failed & phase1_abstract_failed
        initial = {
            entity: ("abstract" if entity in phase1_redact_failed else "redact")
            for entity in pii_dict
            if entity not in frozen
        }

        def compare(message_a: str, message_b: str) -> str:
            return sensitivity(message_a, message_b)

        def push(queue: list[_PriorityWrapper], transformation: dict[str, str]) -> None:
            nonlocal phase2_pushes
            replacement = build_replacement_map(transformation, redact_map, abstract_map, variants_map)
            masked = apply_transformation(prompt, replacement)
            heapq.heappush(queue, _PriorityWrapper((dict(transformation), masked), compare))
            phase2_pushes += 1

        initial_replacement = build_replacement_map(initial, redact_map, abstract_map, variants_map)
        queue: list[_PriorityWrapper] = []
        heapq.heappush(queue, _PriorityWrapper((initial, apply_transformation(prompt, initial_replacement)), compare))
        visited: set[frozenset[tuple[str, str]]] = set()
        selected: dict[str, str] = {}
        selected_evaluation: dict[str, Any] | None = None
        selected_pass = False
        while queue:
            wrapper = heapq.heappop(queue)
            transformation, masked = wrapper.value
            del masked
            state_key = frozenset(transformation.items())
            if state_key in visited:
                continue
            visited.add(state_key)
            phase2_pops += 1
            passed, _, evaluation = evaluate(transformation, "phase2")
            if passed:
                selected = dict(transformation)
                selected_evaluation = evaluation
                selected_pass = True
                break
            for entity, action in list(transformation.items()):
                if entity in frozen:
                    continue
                child = dict(transformation)
                if action == "redact":
                    child[entity] = "abstract"
                elif action == "abstract":
                    del child[entity]
                else:
                    continue
                push(queue, child)

        action_map = {entity: selected.get(entity, "retain") for entity in pii_dict}
        return {
            "status": "ok",
            "sample_id": row["sample_id"],
            "dataset": row["dataset"],
            "prompt": row["prompt"],
            "information_units": row.get("information_units", []),
            "allocation_policy": {
                "action_map": action_map,
                "allocated_units": [
                    {"unit_id": entity, "action": action}
                    for entity, action in action_map.items()
                ],
            },
            "utility": selected_evaluation.get("evaluation") if selected_evaluation else (
                {"utility": 0.0, "passed": False} if utility_cache else None
            ),
            "reference_response": reference,
            "cloud_response": selected_evaluation.get("cloud_response") if selected_evaluation else reference,
            "search": {
                "algorithm": "original_operationalize_dm_clean_bc47764",
                "phase1_utility_calls": phase1_calls,
                "phase1_redact_failed": sorted(phase1_redact_failed),
                "phase1_abstract_failed": sorted(phase1_abstract_failed),
                "phase1_frozen": sorted(frozen),
                "phase2_states_popped": phase2_pops,
                "phase2_states_pushed": phase2_pushes,
                "visited_states": len(visited),
                "sensitivity_api_calls": int(getattr(sensitivity, "api_calls", 0)),
                "selected_utility_pass": selected_pass,
                "utility_cache_entries": len(utility_cache),
            },
            "protocol": {
                "target_model": self.args.cloud_model,
                "target_base_url": self.cloud_base_url,
                "target_thinking_mode": self.args.cloud_thinking_mode,
                "utility_model": self.args.utility_model,
                "utility_threshold": self.args.utility_threshold,
                "sensitivity_model": self.args.sensitivity_model,
                "sensitivity_backend": self.sensitivity_backend,
                "sensitivity_model_path": self.args.sensitivity_model_path or None,
                "local_refine": False,
                "failure_aware_repair": False,
            },
        }

    def run(self, output_dir: Path, resume: bool = False) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / "baseline_results.jsonl"
        failure_path = output_dir / "baseline_failures.jsonl"
        existing = []
        if resume and result_path.exists():
            existing = [row for row in self._read(result_path) if row.get("status") == "ok"]
        completed = {str(row.get("sample_id")) for row in existing}
        rows = [row for row in self.rows if str(row["sample_id"]) not in completed]
        mode = "a" if resume and result_path.exists() else "w"
        ok_count = len(existing)
        failed_count = 0
        with result_path.open(mode, encoding="utf-8") as output:
            failures = failure_path.open("a" if resume else "w", encoding="utf-8")
            try:
                for index, row in enumerate(rows, start=1):
                    started = time.perf_counter()
                    try:
                        reference, cached = self._reference(row)
                        result = self._search(row, reference)
                        result["timing"] = {"sample_seconds": time.perf_counter() - started}
                        result["reference_cache_hit"] = cached
                        output.write(json.dumps(result, ensure_ascii=False) + "\n")
                        output.flush()
                        ok_count += 1
                        if not self.args.no_progress:
                            print(f"[baseline] {ok_count}/{len(self.rows)} {row['sample_id']} ok", flush=True)
                    except Exception as exc:
                        failed_count += 1
                        payload = {
                            "status": "error",
                            "sample_id": row.get("sample_id"),
                            "dataset": row.get("dataset"),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                        failures.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        failures.flush()
                        if self.args.strict:
                            raise
            finally:
                failures.close()
        summary = {
            "input": str(self.args.input),
            "output": str(result_path),
            "rows": len(self.rows),
            "completed_rows": ok_count,
            "failed_rows": failed_count,
            "frozen_manifest": frozen_manifest(self.rows, self.args.input),
            "reference_response_cache": str(self.references.path),
            "protocol": {
                "algorithm": "original_operationalize_dm_clean_bc47764",
                "target_model": self.args.cloud_model,
                "target_base_url": self.cloud_base_url,
                "target_thinking_mode": self.args.cloud_thinking_mode,
                "utility_model": self.args.utility_model,
                "utility_threshold": self.args.utility_threshold,
                "sensitivity_model": self.args.sensitivity_model,
                "sensitivity_backend": self.sensitivity_backend,
                "sensitivity_model_path": self.args.sensitivity_model_path or None,
                "local_refine": False,
                "failure_aware_repair": False,
            },
            "cloud_diagnostics": {
                "api_calls": self.cloud.api_calls,
                "cache_hits": self.cloud.generate_count,
                "failures": self.cloud.failures,
                "retries": self.cloud.retry_count,
                "empty_completions": self.cloud.empty_completions,
            },
            "utility_diagnostics": self.utility_judge.diagnostics() if self.utility_judge else None,
        }
        (output_dir / "baseline_run_manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    @staticmethod
    def _read(path: Path) -> list[dict[str, Any]]:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Frozen samples JSONL produced by freeze_operationalize_dm_p0.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cloud-model", default=os.getenv("OPENAI_CLOUD_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--cloud-api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--cloud-base-url-env", default="DEEPSEEK_BASE_URL")
    parser.add_argument("--cloud-thinking-mode", choices=["auto", "enabled", "disabled"], default="disabled")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--cloud-response-cache", default=None)
    parser.add_argument("--reference-response-cache", required=True)
    parser.add_argument("--utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--utility-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--utility-base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--utility-cache", default=None)
    parser.add_argument("--utility-threshold", type=float, default=0.8)
    parser.add_argument("--sensitivity-model", default="peach-lab/privacy-comparator")
    parser.add_argument(
        "--sensitivity-model-path",
        default=os.getenv("MSI_SENSITIVITY_MODEL_PATH", ""),
        help="Local LoRA adapter directory; bypasses FIREWORKS_API_KEY when set",
    )
    parser.add_argument(
        "--sensitivity-base-model-path",
        default=os.getenv("MSI_SENSITIVITY_BASE_MODEL_PATH", os.getenv("MSI_LOCAL_MODEL_PATH", "")),
    )
    parser.add_argument(
        "--sensitivity-device",
        default=os.getenv("MSI_SENSITIVITY_DEVICE", os.getenv("MSI_DEVICE", "cuda")),
    )
    parser.add_argument(
        "--sensitivity-torch-dtype",
        default=os.getenv("MSI_SENSITIVITY_TORCH_DTYPE", os.getenv("MSI_TORCH_DTYPE", "bf16")),
    )
    parser.add_argument("--sensitivity-max-new-tokens", type=int, default=128)
    parser.add_argument("--sensitivity-api-key-env", default="FIREWORKS_API_KEY")
    parser.add_argument("--sensitivity-base-url-env", default="FIREWORKS_BASE_URL")
    parser.add_argument("--sensitivity-base-url", default="https://api.fireworks.ai/inference/v1")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    load_project_env()
    args = build_parser().parse_args()
    if args.max_new_tokens < 1 or args.limit is not None and args.limit < 1:
        raise ValueError("--max-new-tokens must be positive and --limit, when set, must be positive")
    if not 0.0 <= args.utility_threshold <= 1.0:
        raise ValueError("--utility-threshold must be in [0, 1]")
    rows = load_frozen_rows(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No frozen rows found")
    runner = PairedBaselineRunner(args, rows)
    runner.run(Path(args.output_dir), resume=args.resume)


if __name__ == "__main__":
    main()
