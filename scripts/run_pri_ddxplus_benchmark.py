#!/usr/bin/env python
"""Run the five fixed TE-MSI policies over a prepared Pri-NLICE JSONL."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend
from te_msi.exposure.versioning import build_runtime_fast_tie_config, frozen_fast_tie_metadata, load_fast_tie_config
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.pipeline.action_comparison import ActionComparisonRunner, identity_visible_to_cloud
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.router.model_manager import DependencyModelManager
from te_msi.utility.evaluator import MedicalDiagnosisUtilityEvaluator
from te_msi.utility.reference_similarity import ReferenceSimilarityEvaluator
from te_msi.utility.versioning import frozen_utility_metadata, load_utility_config


DEFAULT_POLICIES = ["all_retain", "bootstrap", "privacy_first", "utility_first", "abstract_clinical"]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    values = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        if isinstance(value, dict):
            values.append(value)
    return values


def _completed_sample_ids(path: Path, expected_policies: set[str]) -> set[str]:
    if not path.exists():
        return set()
    seen: dict[str, set[str]] = {}
    for row in _read_jsonl(path):
        if row.get("status") != "ok":
            continue
        seen.setdefault(str(row.get("sample_id")), set()).add(str(row.get("policy_name")))
    return {sample_id for sample_id, policies in seen.items() if expected_policies <= policies}


def _existing_result_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {
        (str(row.get("sample_id")), str(row.get("policy_name")))
        for row in _read_jsonl(path)
        if row.get("status") == "ok"
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Pri-Ddxplus_NLICE TE-MSI benchmark")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--cloud-model-path", required=True)
    parser.add_argument("--embedding-model-path", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backbone-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16")
    parser.add_argument("--semantic-backend", choices=["minilm", "none"], default="minilm")
    parser.add_argument("--semantic-backend-mode", choices=["auto", "sentence_transformers", "transformers"], default="auto")
    parser.add_argument("--semantic-device", default=None)
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--strict-request-aware-recoverability", action="store_true")
    parser.add_argument("--skip-local-refine", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--utility-mode", choices=["none", "deterministic", "local", "gpt4o", "all"], default="local")
    parser.add_argument("--utility-threshold", type=float, default=0.8)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--generation-seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.skip_local_refine:
        raise SystemExit("This cloud-only benchmark must use --skip-local-refine; Qwen is intentionally disabled")
    if args.utility_mode in {"gpt4o", "all"}:
        print("[INFO] GPT-4o judging is deferred; run add_gpt4o_utility_judgments.py after this benchmark.", file=sys.stderr)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "policy_results.jsonl"
    failures_path = output_dir / "failures.jsonl"
    samples = _read_jsonl(Path(args.input))
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    policies = list(dict.fromkeys(args.policies))
    if "all_retain" not in policies:
        raise SystemExit("all_retain is required as the utility reference policy")
    policies = ["all_retain"] + [name for name in policies if name != "all_retain"]
    if not args.resume:
        results_path.unlink(missing_ok=True)
        failures_path.unlink(missing_ok=True)
    completed = _completed_sample_ids(results_path, set(policies)) if args.resume else set()
    existing_keys = _existing_result_keys(results_path) if args.resume else set()

    random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.generation_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.generation_seed)
    except ImportError:
        pass

    fast_tie_data = load_fast_tie_config()
    fast_config = build_runtime_fast_tie_config(
        fast_tie_data,
        embedding_model_path=args.embedding_model_path,
        enable_semantic_embeddings=args.semantic_backend == "minilm",
        semantic_backend_mode=args.semantic_backend_mode,
        semantic_device=args.semantic_device or args.device,
        semantic_local_files_only=args.semantic_local_files_only,
        strict_real_semantic_backend=args.strict_real_semantic_backend,
        recoverability_mode=args.recoverability_mode,
        recoverability_total_component=args.recoverability_total_component,
        local_exposure_mode=args.local_exposure_mode,
        exposure_aggregation_level=args.exposure_aggregation_level,
        strict_request_aware_recoverability=args.strict_request_aware_recoverability,
    )
    semantic_backend = (
        MiniLMSimilarityBackend(
            model_path=args.embedding_model_path,
            device=args.semantic_device or args.device,
            backend_mode=args.semantic_backend_mode,
            local_files_only=args.semantic_local_files_only,
        )
        if args.semantic_backend == "minilm" else None
    )
    fast_tie_estimator = FastTIEEstimator(fast_config, semantic_backend=semantic_backend)
    similarity = ReferenceSimilarityEvaluator(fast_tie_estimator.semantic_backend)
    utility_evaluator = MedicalDiagnosisUtilityEvaluator(similarity)
    dependency_manager = DependencyModelManager(args.backbone_path, device=args.device)
    iu_parser = RuleInformationParser()
    cloud_client = HFChatModelClient(args.cloud_model_path, device=args.device, torch_dtype=args.torch_dtype)
    runner = ActionComparisonRunner(
        checkpoint_dir=args.checkpoint_dir,
        backbone_path=args.backbone_path,
        cloud_model_path=args.cloud_model_path,
        local_model_path="",
        device=args.device,
        torch_dtype=args.torch_dtype,
        run_cloud=True,
        dry_run=False,
        skip_local_refine=True,
        exposure_estimator="fast_tie_v1",
        embedding_model_path=args.embedding_model_path,
        enable_exposure_embeddings=args.semantic_backend == "minilm",
        semantic_backend_mode=args.semantic_backend_mode,
        semantic_device=args.semantic_device or args.device,
        semantic_local_files_only=args.semantic_local_files_only,
        strict_real_semantic_backend=args.strict_real_semantic_backend,
        recoverability_mode=args.recoverability_mode,
        recoverability_total_component=args.recoverability_total_component,
        local_exposure_mode=args.local_exposure_mode,
        exposure_aggregation_level=args.exposure_aggregation_level,
        strict_request_aware_recoverability=args.strict_request_aware_recoverability,
    )
    run_config = {
        **vars(args),
        "input": str(args.input),
        "output_dir": str(output_dir),
        "policies": policies,
        "local_model_loaded": False,
        "qwen_loaded": False,
        "gpt_judge_deferred": args.utility_mode in {"gpt4o", "all"},
        **frozen_fast_tie_metadata(fast_tie_data),
        **frozen_utility_metadata(load_utility_config()),
    }
    _write_json(output_dir / "run_config.json", run_config)
    source_manifest_path = Path(args.input).with_suffix(".manifest.json")
    dataset_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8")) if source_manifest_path.exists() else {
        "source_file": str(args.input), "sample_count": len(samples), "manifest_inferred": True,
    }
    _write_json(output_dir / "dataset_manifest.json", dataset_manifest)

    success = 0
    failures = 0
    started = time.time()
    try:
        for index, sample in enumerate(samples, start=1):
            sample_id = str(sample.get("sample_id", f"sample_{index:06d}"))
            if sample_id in completed:
                continue
            try:
                comparison = runner.run(
                    prompt=str(sample["prompt"]),
                    task_type="medical_diagnosis",
                    instruction=str(sample.get("task", {}).get("instruction", "What is the likely diagnosis?")),
                    domain="medical",
                    policy_names=policies,
                    shared_cloud_client=cloud_client,
                    shared_fast_tie_estimator=fast_tie_estimator,
                    model_manager=dependency_manager,
                    iu_parser_obj=iu_parser,
                )
                responses = {row["policy_name"]: row.get("cloud_response", "") for row in comparison["policy_results"]}
                compute_similarity = args.utility_mode in {"local", "all"}
                utilities = utility_evaluator.evaluate_responses(
                    sample, responses, compute_reference_similarity=compute_similarity
                ) if args.utility_mode != "none" else {}
                for policy_result in comparison["policy_results"]:
                    policy_name = policy_result["policy_name"]
                    if (sample_id, policy_name) in existing_keys:
                        continue
                    record = {
                        "status": "ok",
                        "error": None,
                        "sample_id": sample_id,
                        "source": {
                            "dataset": sample.get("source_dataset"),
                            "file": sample.get("source_file"),
                            "index": sample.get("source_index"),
                        },
                        "clinical_prompt": sample.get("clinical_prompt"),
                        "prompt": sample.get("prompt"),
                        "gold": sample.get("gold"),
                        "cohort": sample.get("cohort"),
                        "augmentation": sample.get("augmentation"),
                        "policy_name": policy_name,
                        "cloud_response": policy_result.get("cloud_response"),
                        "minimal_cloud_request": policy_result.get("minimal_cloud_request"),
                        "allocation_policy": policy_result.get("allocation_policy"),
                        "cloud_observation": policy_result.get("cloud_observation"),
                        "fast_tie": policy_result.get("fast_tie"),
                        "utility": utilities[policy_name].to_dict() if policy_name in utilities else None,
                        "identity_visible_to_cloud": identity_visible_to_cloud(policy_result),
                        "metadata": {
                            "fast_tie": frozen_fast_tie_metadata(fast_tie_data),
                            "utility": utility_evaluator.config_metadata,
                            "utility_mode": args.utility_mode,
                            "utility_threshold": args.utility_threshold,
                        },
                    }
                    _append_jsonl(results_path, record)
                    existing_keys.add((sample_id, policy_name))
                success += 1
            except Exception as exc:
                failures += 1
                failure = {"status": "error", "sample_id": sample_id, "error_type": type(exc).__name__, "error": str(exc)}
                _append_jsonl(failures_path, failure)
                if args.strict:
                    raise
            if index % max(1, args.save_every) == 0:
                _write_json(output_dir / "progress.json", {
                    "processed": index, "total": len(samples), "successful_samples": success,
                    "failed_samples": failures, "elapsed_seconds": round(time.time() - started, 3),
                })
    finally:
        cloud_client.unload()
    cloud_diagnostics = {
        "model_path": args.cloud_model_path,
        "model_load_count": cloud_client.model_load_count,
        "generate_count": cloud_client.generate_count,
        "reused_across_samples": cloud_client.model_load_count == 1 and success > 1,
        "qwen_loaded": False,
    }
    semantic_diagnostics = {
        **similarity.diagnostics(),
        "dependency_model_load_count": dependency_manager.model_load_count,
        "embedding_model_path": args.embedding_model_path,
        "real_backend_required": args.semantic_backend == "minilm",
    }
    _write_json(output_dir / "cloud_model_diagnostics.json", cloud_diagnostics)
    _write_json(output_dir / "semantic_backend_diagnostics.json", semantic_diagnostics)
    _write_json(output_dir / "progress.json", {
        "processed": len(samples), "total": len(samples), "successful_samples": success,
        "failed_samples": failures, "complete": True, "elapsed_seconds": round(time.time() - started, 3),
    })
    print(json.dumps({"output_dir": str(output_dir), "successful_samples": success, "failed_samples": failures,
                      "cloud_model_load_count": cloud_client.model_load_count,
                      "semantic_model_load_count": semantic_diagnostics["model_load_count"]}, indent=2))


if __name__ == "__main__":
    main()
