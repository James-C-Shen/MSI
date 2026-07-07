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
from te_msi.dependency.category_normalizer import normalize_iu_category  # noqa: E402
from te_msi.dependency.post_calibration import apply_post_inference_calibration  # noqa: E402
from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.privacy.privacy_risk import estimate_privacy_risk  # noqa: E402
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


def set_privacy_risk(iu, risk: float) -> None:
    """Set privacy risk for dict or object units."""
    value = float(risk)
    if isinstance(iu, dict):
        iu["privacy_risk"] = value
        return
    setattr(iu, "privacy_risk", value)


def normalize_information_units(units: list, task_type: str | None = None) -> list:
    """Normalize IU categories before dependency inference."""
    for iu in units:
        category = normalize_iu_category(get_unit_category(iu), get_unit_text(iu), task_type=task_type)
        set_unit_category(iu, category)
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
) -> dict:
    """Serialize an IU with complete inference output schema."""
    if isinstance(iu, dict):
        category = normalize_iu_category(iu.get("semantic_category", iu.get("category", "unknown")), get_unit_text(iu), task_type=task_type)
        raw_content = get_unit_text(iu)
        span = iu.get("span")
        current_risk = iu.get("privacy_risk", 0.0)
    else:
        category = normalize_iu_category(get_unit_category(iu), get_unit_text(iu), task_type=task_type)
        raw_content = get_unit_text(iu)
        span = [iu.start, iu.end] if getattr(iu, "start", None) is not None and getattr(iu, "end", None) is not None else None
        current_risk = getattr(iu, "privacy_risk", 0.0)

    estimated_risk = estimate_privacy_risk(category, raw_content, task_type=task_type)
    privacy_risk = max(float(current_risk or 0.0), estimated_risk)
    dependency = float(_get_unit_value(iu, "dependency", default=_get_unit_value(iu, "task_dependency", default=0.0)))
    dependency = apply_post_inference_calibration(category, dependency, prompt=prompt, task_type=task_type)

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

    return {
        "id": uid,
        "raw_content": raw_content,
        "span": span,
        "semantic_category": category,
        "privacy_risk": round(privacy_risk, 4),
        "task_dependency": round(dependency, 4),
        "dependency": round(dependency, 4),
        "attention": round(float(attention), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TE-MSI dependency inference on a prompt"
    )
    parser.add_argument("--prompt", required=True, help="Raw user prompt")
    parser.add_argument("--task-type", default="general_qa", help="Task type label")
    parser.add_argument("--task-id", default="inf-001", help="Task identifier")
    parser.add_argument(
        "--instruction",
        default="Answer the question based on the provided information.",
        help="Task instruction",
    )
    parser.add_argument("--domain", default=None, help="Task domain")
    parser.add_argument(
        "--checkpoint", required=True, help="Path to trained model checkpoint"
    )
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

    # Device
    device_str = args.device
    if device_str == "auto":
        if torch.cuda.is_available():
            device_str = "cuda"
        else:
            device_str = "cpu"
    elif device_str.startswith("cuda") and not torch.cuda.is_available():
        if args.no_cuda_fallback:
            raise RuntimeError("CUDA requested but not available")
        print("[WARN] CUDA not available, falling back to CPU")
        device_str = "cpu"

    # Task
    task = Task(
        task_id=args.task_id,
        task_type=args.task_type,
        instruction=args.instruction,
        domain=args.domain,
    )

    # Parse
    if args.parser == "rule":
        iu_parser_obj = RuleInformationParser()
    else:
        iu_parser_obj = RuleInformationParser()

    information_units = iu_parser_obj.parse(args.prompt, task)
    normalize_information_units(information_units, task_type=args.task_type)
    for iu in information_units:
        risk = estimate_privacy_risk(get_unit_category(iu), get_unit_text(iu), task_type=args.task_type)
        set_privacy_risk(iu, risk)
    print(f"Parsed {len(information_units)} Information Units", file=sys.stderr)

    # Model
    checkpoint = torch.load(args.checkpoint, map_location=device_str, weights_only=False)
    # Infer d_model from checkpoint
    state = checkpoint["model_state_dict"]
    d_model = state["task_encoder.proj.weight"].shape[0]

    model = DependencyModel(
        backbone_name=args.backbone_path,
        d_model=d_model,
        device=device_str,
    )
    model.load_state_dict(state)
    model.to(device_str)
    model.eval()

    # Predict (with attention weights for interpretability)
    with torch.no_grad():
        scores, attn_weights = model(task, information_units, return_attention=True)

    # Build output
    output = {
        "task": task.to_dict(),
        "prompt": args.prompt,
        "information_units": [],
    }
    # Normalize attention weights for display
    attn_list = attn_weights.tolist()
    attn_sum = sum(attn_list) or 1.0
    for iu, score, attn in zip(information_units, scores.tolist(), attn_list):
        pred_dependency = float(score)
        set_dependency_score(iu, pred_dependency)
        entry = serialize_inference_unit(
            iu,
            attention=attn / attn_sum,
            prompt=args.prompt,
            task_type=args.task_type,
        )
        output["information_units"].append(entry)

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
