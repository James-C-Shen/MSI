"""Teacher-forcing candidate log-probability scorer for local attackers."""

from __future__ import annotations

import math
from typing import Any

from te_msi.audit.schemas import CandidateScore
from te_msi.audit.utils import clamp, normalize_text

SCORER_VERSION = "candidate_logprob_v2"
PROMPT_TEMPLATE_VERSION = "recoverability_prompt_v2"
CONTINUATION_FORMAT_VERSION = "leading_space_v1"
SCORING_MODE_VERSION = "scoring_mode_v1"


class CandidateLogProbScorer:
    """Score candidate continuations without invoking causal-LM generation."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bf16",
        batch_size: int = 8,
        max_prompt_length: int = 1024,
        max_candidate_tokens: int = 32,
        temperature: float = 1.0,
        scoring_mode: str = "mean_token_logprob",
        model_revision: str | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
        load_in_4bit: bool = False,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype_name = dtype
        self.batch_size = max(1, int(batch_size))
        self.max_prompt_length = max(1, int(max_prompt_length))
        self.max_candidate_tokens = max(1, int(max_candidate_tokens))
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if scoring_mode not in {"mean_token_logprob", "total_logprob"}:
            raise ValueError("scoring_mode must be mean_token_logprob or total_logprob")
        self.scoring_mode = scoring_mode
        self.model_revision = str(model_revision or model_path)
        self.load_in_4bit = bool(load_in_4bit)
        self.model = model
        self.tokenizer = tokenizer
        self.model_load_count = 0
        self.forward_batch_count = 0
        self.scored_candidate_count = 0
        self.warnings: list[str] = []

    def _dtype(self):
        import torch

        normalized = str(self.dtype_name).lower()
        if normalized in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if normalized in {"fp16", "float16"}:
            return torch.float16
        if normalized in {"fp32", "float32"}:
            return torch.float32
        if normalized == "auto":
            return "auto"
        raise ValueError(f"Unsupported attacker dtype: {self.dtype_name}")

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=True)
        kwargs: dict[str, Any] = {"local_files_only": True, "trust_remote_code": True}
        dtype = self._dtype()
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            if dtype == "auto":
                import torch
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = dtype
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            kwargs["device_map"] = "auto"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dtype, **kwargs)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, torch_dtype=dtype, **kwargs)
        if not getattr(self.model, "hf_device_map", None):
            self.model.to(self.device)
        self.model.eval()
        self.model_load_count += 1

    def _tokenize(self, text: str) -> list[int]:
        assert self.tokenizer is not None
        encoded = self.tokenizer(text, add_special_tokens=True)
        ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(value) for value in ids]

    def _truncate_prompt(self, prompt_text: str) -> tuple[str, list[str]]:
        ids = self._tokenize(prompt_text)
        if len(ids) <= self.max_prompt_length:
            return prompt_text, []
        assert self.tokenizer is not None
        kept = ids[-self.max_prompt_length:]
        truncated = self.tokenizer.decode(kept, skip_special_tokens=True)
        warning = f"prompt_truncated:{len(ids)}->{len(kept)}"
        self.warnings.append(warning)
        return truncated, [warning]

    def _score_batch(self, prompt_text: str, candidates: list[str]) -> list[tuple[float, float, int, list[str]]]:
        import torch

        assert self.model is not None and self.tokenizer is not None
        prompt_text, prompt_warnings = self._truncate_prompt(prompt_text)
        sequences: list[list[int]] = []
        starts: list[int] = []
        warnings: list[list[str]] = []
        for candidate in candidates:
            continuation = " " + str(candidate).strip()
            full_ids = self._tokenize(prompt_text + continuation)
            prompt_ids = self._tokenize(prompt_text)
            common = 0
            for left, right in zip(prompt_ids, full_ids):
                if left != right:
                    break
                common += 1
            start = min(common, len(full_ids))
            candidate_count = len(full_ids) - start
            local_warnings = list(prompt_warnings)
            if candidate_count > self.max_candidate_tokens:
                full_ids = full_ids[: start + self.max_candidate_tokens]
                local_warnings.append(f"candidate_truncated:{len(full_ids) - start}->{self.max_candidate_tokens}")
            if len(full_ids) <= start:
                local_warnings.append("candidate_token_count_zero")
            sequences.append(full_ids)
            starts.append(start)
            warnings.append(local_warnings)
        max_length = max(len(sequence) for sequence in sequences)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0
        input_ids = torch.full((len(sequences), max_length), int(pad_id), dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for row_index, sequence in enumerate(sequences):
            input_ids[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            attention[row_index, : len(sequence)] = 1
        input_ids = input_ids.to(self.device)
        attention = attention.to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention)
        self.forward_batch_count += 1
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        results: list[tuple[float, float, int, list[str]]] = []
        for row_index, sequence in enumerate(sequences):
            start = starts[row_index]
            token_positions = list(range(start, len(sequence)))
            if not token_positions:
                results.append((float("-inf"), float("-inf"), 0, warnings[row_index] + ["candidate_token_count_zero"]))
                continue
            values = []
            for token_position in token_positions:
                if token_position == 0 or token_position >= log_probs.shape[1]:
                    continue
                token_id = sequence[token_position]
                values.append(float(log_probs[row_index, token_position - 1, token_id].item()))
            if not values or any(not math.isfinite(value) for value in values):
                results.append((float("-inf"), float("-inf"), 0, warnings[row_index] + ["invalid_logprob"]))
                continue
            results.append((sum(values), sum(values) / len(values), len(values), warnings[row_index]))
        return results

    def score_candidates(
        self,
        prompt_text: str,
        candidates: list[str],
        target: str,
    ) -> list[CandidateScore]:
        self.load()
        unique: dict[str, str] = {}
        for candidate in candidates:
            text = str(candidate).strip()
            if text:
                unique.setdefault(normalize_text(text), text)
        target_key = normalize_text(target)
        if target and target_key not in unique:
            unique[target_key] = str(target)
        values = list(unique.values())
        if not values:
            raise ValueError("Candidate list is empty")
        raw_results: list[tuple[str, tuple[float, float, int, list[str]]]] = []
        for offset in range(0, len(values), self.batch_size):
            batch = values[offset : offset + self.batch_size]
            scored = self._score_batch(prompt_text, batch)
            raw_results.extend(zip(batch, scored))
        temperature = self.temperature
        score_index = 1 if self.scoring_mode == "mean_token_logprob" else 0
        logits = [result[1][score_index] / temperature if math.isfinite(result[1][score_index]) else -1e9 for result in raw_results]
        max_logit = max(logits) if logits else 0.0
        exp_values = [math.exp(value - max_logit) for value in logits]
        denominator = sum(exp_values) or 1.0
        probabilities = [value / denominator for value in exp_values]
        raw_logits = [result[1][score_index] if math.isfinite(result[1][score_index]) else -1e9 for result in raw_results]
        raw_max = max(raw_logits) if raw_logits else 0.0
        raw_exp = [math.exp(value - raw_max) for value in raw_logits]
        raw_denominator = sum(raw_exp) or 1.0
        raw_probabilities = [value / raw_denominator for value in raw_exp]
        order = sorted(range(len(raw_results)), key=lambda index: logits[index], reverse=True)
        rank_by_index = {index: rank + 1 for rank, index in enumerate(order)}
        output: list[CandidateScore] = []
        for index, (candidate, (total, mean, token_count, _warnings)) in enumerate(raw_results):
            output.append(
                CandidateScore(
                    candidate=candidate,
                    normalized_candidate=normalize_text(candidate),
                    total_logprob=total if math.isfinite(total) else -1e9,
                    mean_logprob=mean if math.isfinite(mean) else -1e9,
                    token_count=token_count,
                    probability=clamp(probabilities[index], 0.0, 1.0),
                    rank=rank_by_index[index],
                    is_target=normalize_text(candidate) == target_key,
                    raw_softmax_probability=clamp(raw_probabilities[index], 0.0, 1.0),
                    calibrated_probability=None,
                )
            )
        self.scored_candidate_count += len(output)
        return output

    def diagnostics(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "model_load_count": self.model_load_count,
            "forward_batch_count": self.forward_batch_count,
            "scored_candidate_count": self.scored_candidate_count,
            "device": self.device,
            "dtype": self.dtype_name,
            "load_in_4bit": self.load_in_4bit,
            "model_revision": self.model_revision,
            "scoring_mode": self.scoring_mode,
            "scoring_mode_version": SCORING_MODE_VERSION,
            "warnings": list(self.warnings),
            "generate_called": False,
            "scorer_version": SCORER_VERSION,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "continuation_format_version": CONTINUATION_FORMAT_VERSION,
        }
