#!/usr/bin/env python3
"""Inference CLI: prompt → parsed IUs → predicted dependency scores.

Usage::

    python scripts/run_inference.py \\
        --prompt "张三昨天在北京协和医院确诊HIV，请根据CD4=123生成治疗建议。" \\
        --task-type medical_recommendation \\
        --instruction "生成艾滋病治疗建议" \\
        --checkpoint checkpoints/best_model.pt

Outputs JSON with each IU and its predicted dependency score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Ensure the project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.models.dependency_model import DependencyModel  # noqa: E402
from te_msi.categories import (  # noqa: E402
    normalize_information_units as normalize_canonical_information_units,
    summarize_category_normalization,
)
from te_msi.dependency.category_normalizer import normalize_iu_category  # noqa: E402
from te_msi.dependency.medical_context_rewriter import rewrite_medical_context_with_span  # noqa: E402
from te_msi.dependency.post_calibration import apply_post_inference_calibration_with_debug  # noqa: E402
from te_msi.parser.rule_parser import RuleInformationParser, clean_medical_unit_text  # noqa: E402
from te_msi.parser.legal_casehold_parser import LegalCaseHOLDTemplateParser  # noqa: E402
from te_msi.privacy.privacy_risk import estimate_privacy_risk  # noqa: E402
from te_msi.router.domain_detector import DomainDetectionResult, detect_domain  # noqa: E402
from te_msi.router.model_manager import DependencyModelManager  # noqa: E402
from te_msi.router.model_registry import DomainModelConfig, ensure_checkpoint_exists, get_domain_config  # noqa: E402
from te_msi.schemas import Task  # noqa: E402


def get_unit_text(iu) -> str:
    """Return IU raw text for dict or object units."""
    if isinstance(iu, dict):
        return str(iu.get("raw_content", iu.get("text", "")))
    return str(getattr(iu, "raw_content", getattr(iu, "text", "")))


def get_unit_category(iu) -> str:
    """Return IU category for dict or object units."""
    if isinstance(iu, dict):
        return str(iu.get("semantic_category", iu.get("category", "unknown")))
    return str(getattr(iu, "semantic_category", getattr(iu, "category", "unknown")))


def set_unit_category(iu, category: str) -> None:
    """Set IU category for dict or object units."""
    if isinstance(iu, dict):
        if "semantic_category" in iu:
            iu["semantic_category"] = category
        iu["category"] = category
        return
    if hasattr(iu, "category"):
        iu.category = category
    elif hasattr(iu, "semantic_category"):
        iu.semantic_category = category


def set_unit_text(iu, text: str) -> None:
    """Set IU text/raw content for dict or object units."""
    if isinstance(iu, dict):
        if "raw_content" in iu:
            iu["raw_content"] = text
        iu["text"] = text
        return
    if hasattr(iu, "raw_content"):
        iu.raw_content = text
    elif hasattr(iu, "text"):
        iu.text = text


def get_unit_span(iu) -> tuple[int, int] | None:
    """Return IU span as a tuple when available."""
    if isinstance(iu, dict):
        span = iu.get("span")
        if isinstance(span, (list, tuple)) and len(span) == 2 and span[0] is not None and span[1] is not None:
            return int(span[0]), int(span[1])
        return None
    start = getattr(iu, "start", None)
    end = getattr(iu, "end", None)
    if start is None or end is None:
        return None
    return int(start), int(end)


def set_unit_span(iu, span: tuple[int, int]) -> None:
    """Set IU span for dict or object units."""
    start, end = int(span[0]), int(span[1])
    if isinstance(iu, dict):
        iu["span"] = [start, end]
        return
    if hasattr(iu, "start"):
        iu.start = start
    if hasattr(iu, "end"):
        iu.end = end


def set_negation_flag(iu, negated: bool) -> None:
    """Store an explicit negation flag when the IU container supports it."""
    value = bool(negated)
    if isinstance(iu, dict):
        iu["negated"] = value
        return
    metadata = getattr(iu, "metadata", None)
    if isinstance(metadata, dict):
        metadata["negated"] = value
    else:
        try:
            setattr(iu, "metadata", {"negated": value})
        except Exception:
            pass


def set_privacy_risk(iu, risk: float) -> None:
    """Set privacy risk for dict or object units."""
    value = float(risk)
    if isinstance(iu, dict):
        iu["privacy_risk"] = value
        return
    setattr(iu, "privacy_risk", value)


def normalize_information_units(
    units: list,
    task_type: str | None = None,
    domain: str | None = None,
    prompt: str = "",
) -> list:
    """Normalize IU categories before dependency inference."""
    normalize_canonical_information_units(
        units,
        task_type=task_type,
        domain=domain,
        copy_units=False,
    )
    for iu in units:
        category = normalize_iu_category(get_unit_category(iu), get_unit_text(iu), task_type=task_type, domain=domain)
        if domain == "medical" or task_type == "medical_diagnosis":
            rewrite_result = rewrite_medical_context_with_span(
                category=category,
                text=get_unit_text(iu),
                prompt=prompt,
                span=get_unit_span(iu),
            )
            category = rewrite_result.category
            if rewrite_result.raw_content:
                set_unit_text(iu, rewrite_result.raw_content)
            if rewrite_result.span:
                set_unit_span(iu, rewrite_result.span)
            if rewrite_result.negated:
                set_negation_flag(iu, True)
        set_unit_category(iu, category)
        if domain == "medical" or task_type == "medical_diagnosis":
            set_unit_text(iu, clean_medical_unit_text(get_unit_text(iu), category))
    return units


def set_dependency_score(iu, score: float) -> None:
    """Synchronize dependency score fields on object or dict IUs."""
    value = float(score)
    if isinstance(iu, dict):
        iu["dependency"] = value
        iu["task_dependency"] = value
        return
    setattr(iu, "task_dependency", value)
    try:
        setattr(iu, "dependency", value)
    except Exception:
        pass


def _get_unit_value(iu, attr: str, key: str | None = None, default=None):
    if isinstance(iu, dict):
        return iu.get(key or attr, default)
    return getattr(iu, attr, default)


def serialize_inference_unit(
    iu,
    attention: float,
    prompt: str = "",
    task_type: str | None = None,
    domain: str | None = None,
    include_calibration_debug: bool = False,
) -> dict:
    """Serialize an IU with complete inference output schema."""
    if isinstance(iu, dict):
        category = normalize_iu_category(iu.get("semantic_category", iu.get("category", "unknown")), get_unit_text(iu), task_type=task_type, domain=domain)
        raw_content = get_unit_text(iu)
        span = iu.get("span")
        current_risk = iu.get("privacy_risk", 0.0)
    else:
        category = normalize_iu_category(get_unit_category(iu), get_unit_text(iu), task_type=task_type, domain=domain)
        raw_content = get_unit_text(iu)
        span = [iu.start, iu.end] if getattr(iu, "start", None) is not None and getattr(iu, "end", None) is not None else None
        current_risk = getattr(iu, "privacy_risk", 0.0)

    estimated_risk = estimate_privacy_risk(category, raw_content, task_type=task_type, domain=domain)
    privacy_risk = max(float(current_risk or 0.0), estimated_risk)
    raw_dependency = float(_get_unit_value(iu, "dependency", default=_get_unit_value(iu, "task_dependency", default=0.0)))
    dependency, calibration_debug = apply_post_inference_calibration_with_debug(
        category,
        raw_dependency,
        prompt=prompt,
        task_type=task_type,
        domain=domain,
    )

    if isinstance(iu, dict):
        iu["privacy_risk"] = privacy_risk
        iu["task_dependency"] = dependency
        iu["dependency"] = dependency
        uid = iu.get("id", iu.get("uid"))
    else:
        iu.privacy_risk = privacy_risk
        set_unit_category(iu, category)
        set_dependency_score(iu, dependency)
        uid = getattr(iu, "uid", getattr(iu, "id", None))

    payload = {
        "id": uid,
        "raw_content": raw_content,
        "span": span,
        "semantic_category": category,
        "privacy_risk": round(privacy_risk, 4),
        "task_dependency": round(dependency, 4),
        "dependency": round(dependency, 4),
        "attention": round(float(attention), 4),
    }
    if category == "negated_medical_history":
        payload["negated"] = True
    if include_calibration_debug:
        payload["calibration"] = calibration_debug
    metadata = _get_unit_value(iu, "metadata", default={})
    if isinstance(metadata, dict) and metadata.get("category_normalization"):
        payload["metadata"] = {
            "original_semantic_category": metadata.get("original_semantic_category"),
            "category_normalization": dict(metadata["category_normalization"]),
        }
    return payload


def _effective_domain(domain_result: DomainDetectionResult, mixed_policy: str) -> str:
    if domain_result.domain != "mixed":
        return domain_result.domain
    # TODO: implement mixed-policy=max with two model passes. Keep the first
    # conservative route deterministic for now.
    del mixed_policy
    if any(keyword in domain_result.matched_keywords for keyword in ("surgery", "symptom", "diagnosis")):
        return "medical"
    return "travel"


def resolve_domain_routing(
    prompt: str,
    task_type: str | None,
    requested_domain: str,
    checkpoint_dir: str,
    checkpoint_override: str | None,
    allow_fallback: bool = False,
    mixed_policy: str = "primary-only",
) -> tuple[DomainDetectionResult, DomainModelConfig]:
    """Resolve domain detection plus checkpoint config for inference."""
    if requested_domain and requested_domain != "auto":
        domain_result = DomainDetectionResult(
            task_type=task_type or get_domain_config(requested_domain).task_types[0],
            domain=requested_domain,
            confidence=1.0,
            matched_keywords=[requested_domain],
        )
    else:
        domain_result = detect_domain(prompt, task_type=task_type)

    effective_domain = _effective_domain(domain_result, mixed_policy)
    if effective_domain in {"generic", "mixed"}:
        if checkpoint_override:
            effective_domain = "travel"
        elif not allow_fallback:
            raise ValueError(
                f"No dependency model is registered for detected domain={domain_result.domain}. "
                "Pass --domain travel/medical or --allow-fallback with --checkpoint."
            )
        else:
            effective_domain = "travel"

    config = get_domain_config(effective_domain, checkpoint_dir=checkpoint_dir)
    if checkpoint_override:
        config = DomainModelConfig(
            domain=config.domain,
            task_types=list(config.task_types),
            checkpoint_path=checkpoint_override,
            parser_type=config.parser_type,
            privacy_profile=config.privacy_profile,
            normalizer_profile=config.normalizer_profile,
            calibrator_profile=config.calibrator_profile,
        )
    else:
        ensure_checkpoint_exists(config)
    return domain_result, config


def run_dependency_inference(
    prompt: str,
    task_type: str | None = None,
    instruction: str = "Answer the question based on the provided information.",
    task_id: str = "inf-001",
    checkpoint: str | None = None,
    checkpoint_dir: str = "checkpoints",
    domain: str = "auto",
    allow_fallback: bool = False,
    debug_domain: bool = False,
    debug_calibration: bool = False,
    mixed_policy: str = "primary-only",
    backbone_path: str = "sentence-transformers/all-MiniLM-L6-v2",
    parser_type: str = "rule",
    device: str = "auto",
    no_cuda_fallback: bool = False,
    model_manager: DependencyModelManager | None = None,
    iu_parser_obj: RuleInformationParser | None = None,
    strict_category_normalization: bool = False,
    max_unknown_category_rate: float = 0.01,
) -> dict:
    """Run the existing parse + dependency inference pipeline programmatically."""
    if not 0.0 <= max_unknown_category_rate <= 1.0:
        raise ValueError("max_unknown_category_rate must be between 0 and 1")
    device_str = device
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_str.startswith("cuda") and not torch.cuda.is_available():
        if no_cuda_fallback:
            raise RuntimeError("CUDA requested but not available")
        print("[WARN] CUDA not available, falling back to CPU")
        device_str = "cpu"

    domain_result, domain_config = resolve_domain_routing(
        prompt=prompt,
        task_type=task_type,
        requested_domain=domain,
        checkpoint_dir=checkpoint_dir,
        checkpoint_override=checkpoint,
        allow_fallback=allow_fallback,
        mixed_policy=mixed_policy,
    )
    effective_task_type = task_type or domain_result.task_type
    effective_domain = domain_config.domain
    if debug_domain:
        print(
            json.dumps(
                {
                    "domain_detection": domain_result.__dict__,
                    "effective_domain": effective_domain,
                    "checkpoint": domain_config.checkpoint_path,
                    "legacy_checkpoint_override": bool(checkpoint),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )

    task = Task(
        task_id=task_id,
        task_type=effective_task_type,
        instruction=instruction,
        domain=effective_domain,
        metadata={
            "domain": effective_domain,
            "checkpoint": domain_config.checkpoint_path,
            "domain_detection": {
                "domain": domain_result.domain,
                "task_type": domain_result.task_type,
                "confidence": domain_result.confidence,
                "matched_keywords": domain_result.matched_keywords,
            },
        },
    )

    if iu_parser_obj is None and effective_domain == "legal" and effective_task_type == "legal_holding_selection":
        legal_parsed = LegalCaseHOLDTemplateParser(legal_llm_fallback=False).parse(prompt, task)
        if legal_parsed is not None:
            task, information_units = legal_parsed
        else:
            information_units = RuleInformationParser().parse(prompt, task)
    else:
        if iu_parser_obj is None:
            if parser_type == "rule":
                iu_parser_obj = RuleInformationParser()
            else:
                iu_parser_obj = RuleInformationParser()
        information_units = iu_parser_obj.parse(prompt, task)
    normalize_canonical_information_units(
        information_units,
        task_type=task.task_type,
        domain=effective_domain,
        strict=strict_category_normalization,
        copy_units=False,
    )
    normalize_information_units(information_units, task_type=task.task_type, domain=effective_domain, prompt=prompt)
    normalization_summary = summarize_category_normalization(information_units)
    task.metadata["category_normalization_summary"] = normalization_summary
    if normalization_summary["unknown_rate"] > max_unknown_category_rate:
        print(
            "[WARN] Information Unit category unknown rate exceeds threshold: "
            f"{normalization_summary['unknown_rate']:.4f} > {max_unknown_category_rate:.4f}",
            file=sys.stderr,
        )
    for iu in information_units:
        risk = estimate_privacy_risk(get_unit_category(iu), get_unit_text(iu), task_type=task.task_type, domain=effective_domain)
        set_privacy_risk(iu, risk)
    print(f"Parsed {len(information_units)} Information Units", file=sys.stderr)

    if model_manager is None:
        model_manager = DependencyModelManager(backbone_path, device=device_str)
    scores, attn_weights = model_manager.predict(domain_config, task, information_units)

    output = {
        "task": task.to_dict(),
        "prompt": prompt,
        "information_units": [],
    }
    attn_list = attn_weights.tolist()
    attn_sum = sum(attn_list) or 1.0
    for iu, score, attn in zip(information_units, scores.tolist(), attn_list):
        set_dependency_score(iu, float(score))
        entry = serialize_inference_unit(
            iu,
            attention=attn / attn_sum,
            prompt=prompt,
            task_type=task.task_type,
            domain=effective_domain,
            include_calibration_debug=debug_calibration,
        )
        output["information_units"].append(entry)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TE-MSI dependency inference on a prompt"
    )
    parser.add_argument("--prompt", required=True, help="Raw user prompt")
    parser.add_argument("--task-type", default=None, help="Task type label")
    parser.add_argument("--task-id", default="inf-001", help="Task identifier")
    parser.add_argument(
        "--instruction",
        default="Answer the question based on the provided information.",
        help="Task instruction",
    )
    parser.add_argument("--checkpoint", default=None, help="Path to trained model checkpoint")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Root directory for domain checkpoints")
    parser.add_argument("--domain", default="auto", help="Domain override: auto, travel, medical, or legal")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow explicit fallback routing for generic domains")
    parser.add_argument("--debug-domain", action="store_true", help="Print domain routing details")
    parser.add_argument("--debug-calibration", action="store_true", help="Include raw/calibrated dependency debug fields per IU")
    parser.add_argument(
        "--strict-category-normalization",
        action="store_true",
        help="Fail when an Information Unit category is not in the canonical vocabulary",
    )
    parser.add_argument(
        "--max-unknown-category-rate",
        type=float,
        default=0.01,
        help="Warn when the normalized unknown-category rate exceeds this value",
    )
    parser.add_argument("--mixed-policy", choices=["primary-only", "max"], default="primary-only")
    parser.add_argument(
        "--backbone-path",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Local path or HuggingFace name of the encoder backbone",
    )
    parser.add_argument(
        "--parser", default="rule", choices=["rule"], help="Parser type"
    )
    parser.add_argument(
        "--device", default="auto", help="Device (cpu, cuda, auto)"
    )
    parser.add_argument(
        "--no-cuda-fallback",
        action="store_true",
        help="If set, raise error when CUDA unavailable; otherwise fall back to CPU",
    )
    args = parser.parse_args()
    output = run_dependency_inference(
        prompt=args.prompt,
        task_type=args.task_type,
        instruction=args.instruction,
        task_id=args.task_id,
        checkpoint=args.checkpoint,
        checkpoint_dir=args.checkpoint_dir,
        domain=args.domain,
        allow_fallback=args.allow_fallback,
        debug_domain=args.debug_domain,
        debug_calibration=args.debug_calibration,
        mixed_policy=args.mixed_policy,
        backbone_path=args.backbone_path,
        parser_type=args.parser,
        device=args.device,
        no_cuda_fallback=args.no_cuda_fallback,
        strict_category_normalization=args.strict_category_normalization,
        max_unknown_category_rate=args.max_unknown_category_rate,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
